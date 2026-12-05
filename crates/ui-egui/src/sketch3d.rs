//! 3D sketching in the viewport (the Sketch Palette's 3D Sketch option): the Line, Arc, Spline,
//! Control Point Spline and Point tools take points off the sketch plane by snapping to model
//! vertices, edges and faces and to points already drawn in 3D; segments that stay on the plane
//! are ordinary sketch lines and arcs. The 3D Line, Arc, Spline, Control Point Spline and Point
//! commands have their own tools: every point they take is a world point, with no on-plane
//! downgrade.
//! A drawn 3D point drags parallel to the sketch plane, as other sketch points do; moving along
//! X, Y or Z is Move/Copy's job (its triad, `sketch.move` with `z`). A control point spline drawn
//! in 3D shows its control polygon, dashed: its inner control points lie off the curve.
//! The 3D Blend Curve tool takes two curve ends instead of points: an end of a curve drawn in 3D
//! or of a model edge included in the sketch, each picked near where it is on screen, and it shows
//! the curve the second click would make (`sketch.blend_curve3d`).
//! Everything else runs `sketch.line3d`, `sketch.arc3d`, `sketch.spline3d`,
//! `sketch.spline3d.control_point`, `sketch.point3d`, `sketch.move3d`, `sketch.move_point`,
//! `sketch.line`, `sketch.arc.three_point`, `sketch.spline.fit_point` and
//! `sketch.spline.control_point`.
//! The Older sketch move handles preference gives a clicked drawn point arrows of its own instead.

use solidcraft_engine::geom::prelude::*;
use std::cell::{Cell, RefCell};

use egui::{Pos2, Rect, Shape, Stroke, vec2};
use serde_json::{Value, json};
use solidcore_record::{Vec2, Vec3};
use solidcraft_kernel::api::record::Plane;

use crate::SolveApp;
use crate::tools::Tool;
use crate::viewport::{Hit, Proj, pick_3d};
use solidcraft_engine::sketch::WireEnd;
use solidcraft_theme::Tokens;

/// Active 3D drawing triad plane while sketching a 3D line (cycled with Tab).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TriadPlane {
    #[default]
    Xy,
    Yz,
    Xz,
}

impl TriadPlane {
    pub fn next(self) -> Self {
        match self {
            TriadPlane::Xy => TriadPlane::Yz,
            TriadPlane::Yz => TriadPlane::Xz,
            TriadPlane::Xz => TriadPlane::Xy,
        }
    }

    pub fn prev(self) -> Self {
        match self {
            TriadPlane::Xy => TriadPlane::Xz,
            TriadPlane::Yz => TriadPlane::Xy,
            TriadPlane::Xz => TriadPlane::Yz,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            TriadPlane::Xy => "XY",
            TriadPlane::Yz => "YZ",
            TriadPlane::Xz => "XZ",
        }
    }

    /// World unit axes `(u, v, normal)` for this triad plane in the sketch's local triad frame.
    fn axes(self, sketch_plane: &Plane) -> (Vec3, Vec3, Vec3) {
        let [ax, ay, az] = solidcraft_engine::sketch::triad_frame_axes(sketch_plane);
        match self {
            TriadPlane::Xy => (ax, ay, az),
            TriadPlane::Yz => (ay, az, ax),
            TriadPlane::Xz => (ax, az, ay),
        }
    }

    fn plane_at(self, anchor: Vec3, sketch_plane: &Plane) -> Option<Plane> {
        let (u, v, _) = self.axes(sketch_plane);
        Plane::new(anchor, u, v)
    }
}

thread_local! {
    /// Points of the curve being drawn in 3D (with the tool they belong to).
    static CHAIN: RefCell<(Option<&'static str>, Vec<Vec3>)> = const { RefCell::new((None, Vec::new())) };
    /// Active triad plane for 3D line drawing and whether Tab explicitly chose it for the current chain.
    static TRIAD: Cell<(TriadPlane, bool)> = const { Cell::new((TriadPlane::Xy, false)) };
    /// The selected drawn 3D point (wire id, fit index), for Delete.
    static SELECTED: RefCell<Option<(String, usize)>> = const { RefCell::new(None) };
    /// A drawn point being dragged.
    static DRAG: RefCell<Option<Drag>> = const { RefCell::new(None) };
    /// Where the cursor would put a point (for the rubber band), and its snap label.
    static HOVER: RefCell<Option<(Vec3, &'static str)>> = const { RefCell::new(None) };
    /// The curve end the 3D Blend Curve tool took first.
    static BLEND_FIRST: RefCell<Option<CurveEnd>> = const { RefCell::new(None) };
    /// The curve end under the cursor while the 3D Blend Curve tool is on.
    static BLEND_HOVER: RefCell<Option<CurveEnd>> = const { RefCell::new(None) };
}

/// The 3D Blend Curve tool's command: it takes two curve ends, not points.
const BLEND: &str = "sketch.blend_curve3d";

/// How near the cursor a curve end is picked by the 3D Blend Curve tool (screen px).
const END_REACH: f32 = 10.0;

/// An end of a 3D curve of the sketch being edited: the sketch, the curve, which end, and where
/// it is.
#[derive(Clone, Debug, PartialEq)]
struct CurveEnd {
    sketch: u64,
    curve: String,
    end: WireEnd,
    at: Vec3,
}

impl CurveEnd {
    /// The end as `sketch.blend_curve3d` takes it: `w1.start`, `w1.end`.
    fn reference(&self) -> String {
        format!("{}.{}", self.curve, if self.end == WireEnd::End { "end" } else { "start" })
    }
}

/// A clicked drawn point's arrow length (screen px), under the Older sketch move handles preference.
const ARROW: f32 = 60.0;

/// Is the sketch being edited a 3D sketch?
pub fn active(app: &SolveApp) -> bool {
    // Asked at every frame: with no sketch open (a joint drag runs only then), the world is not
    // asked for, which would place a drag's frame, every moved body again (#6325).
    let Some(sketch) = app.session.active_sketch else { return false };
    crate::open_meshing::session_world(&app.session).sketch(sketch).is_some_and(|ss| ss.sketch.view.three_d)
}

/// Currently selected triad plane for 3D line drawing.
pub fn active_triad_plane() -> TriadPlane {
    TRIAD.get().0
}

fn line_cmd(cmd: &str) -> bool {
    matches!(cmd, "sketch.line" | "sketch.line3d")
}

/// Whether a 3D line drawing tool (`sketch.line` in 3D sketch or `sketch.line3d`) is active.
pub(crate) fn is_line_tool(app: &SolveApp) -> bool {
    active(app) && app.tool.as_ref().is_some_and(|t| line_cmd(t.cmd))
}

fn line_anchor_for(app: &SolveApp, tool: &Tool) -> Option<Vec3> {
    if !active(app) || !line_cmd(tool.cmd) {
        return None;
    }
    CHAIN.with(|c| {
        let c = c.borrow();
        (c.0 == Some(tool.cmd)).then(|| c.1.last().copied()).flatten()
    })
}

/// The start point of the active 3D line segment being rubber-banded, if one has been placed.
pub(crate) fn active_line_anchor(app: &SolveApp) -> Option<Vec3> {
    let tool = app.tool.as_ref()?;
    line_anchor_for(app, tool)
}

fn reset_line_dim_box(tool: &mut Tool) {
    tool.dim_history.clear();
    tool.dims = vec![crate::sketch_dims::DimBox::new("Length", solidcraft_engine::doc::expr::Kind::Length)];
    tool.dims_stage = 1;
    tool.dims_focus = true;
}

/// Intercept Tab (to cycle XY / YZ / XZ triad plane) and initial numeric digits (to focus the
/// 3D line Length box) before global CAD shortcuts run.
pub(crate) fn handle_line_keys(app: &mut SolveApp, ctx: &egui::Context) {
    if !is_line_tool(app) {
        TRIAD.set((TriadPlane::Xy, false));
        return;
    }
    if ctx.memory(|m| m.top_modal_layer().is_some()) || egui::Popup::is_any_open(ctx) || crate::ui_kit::Menu::any_open(ctx) {
        return;
    }
    let box_id = crate::sketch_dims::box_id(0);
    let focused = ctx.memory(|m| m.focused());
    let anchor = active_line_anchor(app);
    // Cycle XY / YZ / XZ on Tab while viewport or Length box has keyboard (autocomplete already claimed its Tab).
    if focused.is_none_or(|id| id == box_id) {
        let shift_tab = ctx.input_mut(|i| {
            let shift = i.consume_key(egui::Modifiers::SHIFT, egui::Key::Tab);
            let plain = !shift && i.consume_key(egui::Modifiers::NONE, egui::Key::Tab);
            if shift || plain {
                let is_tab = |e: &egui::Event| {
                    matches!(e, egui::Event::Key { key: egui::Key::Tab, modifiers, .. } if !modifiers.ctrl && !modifiers.alt && !modifiers.command)
                };
                i.events.retain(|e| !is_tab(e));
                i.raw.events.retain(|e| !is_tab(e));
                Some(shift)
            } else {
                None
            }
        });
        if let Some(backward) = shift_tab {
            let cur = TRIAD.get().0;
            let next = if backward { cur.prev() } else { cur.next() };
            TRIAD.set((next, true));
            if let (Some(rect), Some(pos)) = (app.viewport.rect, ctx.input(|i| i.pointer.latest_pos()))
                && rect.contains(pos)
            {
                let proj = crate::viewport::projection(app, rect);
                let h = point_at(app, &proj, pos);
                HOVER.with(|x| *x.borrow_mut() = h);
            }
            ctx.memory_mut(|m| {
                m.move_focus(egui::FocusDirection::None);
                if anchor.is_some() || focused == Some(box_id) {
                    m.request_focus(box_id);
                }
            });
            return;
        }
    }
    if anchor.is_some() && focused.is_none() {
        let digit = ctx.input(|i| {
            !i.modifiers.command
                && !i.modifiers.alt
                && i.events
                    .iter()
                    .any(|e| matches!(e, egui::Event::Text(text) if text.chars().next().is_some_and(|c| c.is_ascii_digit() || c == '.')))
        });
        if digit {
            ctx.memory_mut(|m| m.request_focus(box_id));
        }
    }
}

/// Start and effective end of the active 3D line segment (respecting a locked typed `Length`).
pub(crate) fn line_segment_end(app: &SolveApp, tool: &Tool) -> Option<(Vec3, Vec3)> {
    let start = line_anchor_for(app, tool)?;
    let st = crate::open_meshing::session_world(&app.session);
    let ss = app.session.active_sketch.and_then(|s| st.sketch(s))?;
    let raw = HOVER.with(|h| *h.borrow()).map(|(p, _)| p).unwrap_or(start);
    let end = end_for_length(app, tool, ss.plane, start, raw);
    Some((start, end))
}

fn end_for_length(app: &SolveApp, tool: &Tool, sketch_plane: Plane, start: Vec3, raw: Vec3) -> Vec3 {
    let Some(len) = crate::sketch_dims::locked_value(app, tool, "Length").filter(|v| v.is_finite() && *v > 1e-9) else {
        return raw;
    };
    solidcraft_engine::sketch::wire_segment_end_for_length(start, raw, len, TRIAD.get().0.axes(&sketch_plane).0)
}

/// Place the active 3D line segment (applying a driving `Distance` dimension when `Length` was
/// typed), then continue the chain from the placed endpoint.
pub(crate) fn commit_line_segment(app: &mut SolveApp, tool: &mut Tool) -> bool {
    let Some((start, end)) = line_segment_end(app, tool) else { return false };
    place_line_segment(app, tool, start, end)
}

fn place_line_segment(app: &mut SolveApp, tool: &mut Tool, start: Vec3, end: Vec3) -> bool {
    if let Err(err) = crate::sketch_dims::validate(app, tool) {
        app.set_status(err, true);
        return true;
    }
    if start.dist(end) <= 1e-9 {
        return true;
    }
    let locked_expr = crate::sketch_dims::locked_expression(tool, "Length").map(str::trim).filter(|s| !s.is_empty()).map(str::to_string);
    if tool.cmd == "sketch.line3d" && locked_expr.is_none() {
        let mut c = chain();
        if !repeats(&c, end) {
            c.push(end);
            set_chain(Some(tool.cmd), c);
        }
        reset_line_dim_box(tool);
        return true;
    }
    if tool.cmd == "sketch.line3d" {
        let buffered = chain();
        if buffered.len() >= 2 {
            let pts: Vec<Value> = buffered.iter().map(|p| json!([p.x, p.y, p.z])).collect();
            if let Err(e) = app.run("sketch.line3d", json!({ "points": pts })) {
                app.set_status(e, true);
                return true;
            }
        }
    }
    let r = match (locked_expr.as_deref(), tool.cmd == "sketch.line", on_plane(app, start), on_plane(app, end)) {
        (Some(expr), true, Some(qa), Some(qb)) => app.run(
            "sketch.draw.dimensioned",
            json!({
                "command": "sketch.line",
                "params": {"points": [[qa.x, qa.y], [qb.x, qb.y]], "infer": true},
                "dimensions": {"length": expr},
                "as_drawn": false,
                "locate": false
            }),
        ),
        (None, true, Some(qa), Some(qb)) => app.run("sketch.line", json!({"points": [[qa.x, qa.y], [qb.x, qb.y]], "infer": true})),
        (Some(expr), _, _, _) => app.run(
            "sketch.draw.dimensioned",
            json!({
                "command": "sketch.line3d",
                "params": {"points": [[start.x, start.y, start.z], [end.x, end.y, end.z]]},
                "dimensions": {"length": expr},
                "as_drawn": false,
                "locate": false
            }),
        ),
        (None, _, _, _) => app.run("sketch.line3d", json!({"points": [[start.x, start.y, start.z], [end.x, end.y, end.z]]})),
    };
    match r {
        Err(e) => app.set_status(e, true),
        Ok(reply) => {
            if let Some(defined) = reply.get("defined").and_then(Value::as_array)
                && let [name] = defined.iter().filter_map(Value::as_str).collect::<Vec<_>>().as_slice()
            {
                app.set_status(format!("Parameter `{name}` defined"), false);
            }
            set_chain(Some(tool.cmd), vec![end]);
            reset_line_dim_box(tool);
        }
    }
    true
}

fn takes(cmd: &str) -> bool {
    matches!(
        cmd,
        "sketch.line"
            | "sketch.arc.three_point"
            | "sketch.arc3d"
            | "sketch.spline.fit_point"
            | "sketch.point"
            | "sketch.line3d"
            | "sketch.spline3d"
            | "sketch.spline3d.control_point"
            | "sketch.point3d"
    )
}

/// The planar Control Point Spline tool: it is the planar tool, with all it does on the plane,
/// until a click lands off the sketch plane. From that click on, the points clicked are the
/// control points of a 3D curve.
fn lifts(cmd: &str) -> bool {
    cmd == "sketch.spline.control_point"
}

/// The two tools that draw a control point spline: the points clicked are its control points.
fn control_tool(cmd: &str) -> bool {
    lifts(cmd) || cmd == "sketch.spline3d.control_point"
}

/// Whether the curve `cmd`'s tool is drawing has left the plane: its points are in the chain.
fn lifted(cmd: &str) -> bool {
    CHAIN.with(|c| {
        let c = c.borrow();
        c.0 == Some(cmd) && !c.1.is_empty()
    })
}

/// The points a planar tool has taken so far, as world points on the sketch plane.
fn plane_points(app: &SolveApp, tool: &Tool) -> Vec<Vec3> {
    let st = crate::open_meshing::session_world(&app.session);
    let Some(ss) = app.session.active_sketch.and_then(|s| st.sketch(s)) else { return Vec::new() };
    tool.pts.iter().map(|(q, _)| ss.plane.to_world(*q)).collect()
}

/// Degree of the curve the control point spline tools draw, for their preview.
const CONTROL_DEGREE: u8 = 3;

/// Only 3D point-placing tools broaden sketch-point picking; ordinary selection stays local.
pub fn drawing(app: &SolveApp) -> bool {
    active(app) && app.tool.as_ref().is_some_and(|tool| takes(tool.cmd))
}

fn shown_sketch_world(app: &SolveApp) -> std::sync::Arc<solidcraft_engine::doc::ModelState> {
    crate::dim_view::preview_world(app).unwrap_or_else(|| crate::open_meshing::shown_world(app))
}

/// Points drawn in 3D: (wire id, fit index, point).
fn drawn_points(app: &SolveApp) -> Vec<(String, usize, Vec3)> {
    let st = shown_sketch_world(app);
    let Some(ss) = app.session.active_sketch.and_then(|s| st.sketch(s)) else { return Vec::new() };
    ss.sketch.wires.iter().filter(|w| w.ink_diameter.is_none()).flat_map(|w| w.fit.iter().enumerate().map(|(i, p)| (w.id.clone(), i, *p))).collect()
}

/// Included 3D reference points in the active sketch: (point, link is lost).
fn linked_points(app: &SolveApp) -> Vec<(Vec3, bool)> {
    let st = shown_sketch_world(app);
    let Some(ss) = app.session.active_sketch.and_then(|s| st.sketch(s)) else { return Vec::new() };
    let sk = &ss.sketch;
    if sk.view.hide_points || sk.view.hide_projected {
        return Vec::new();
    }
    sk.wires
        .iter()
        .filter(|w| w.ink_diameter.is_none() && w.fit.is_empty() && w.pts.len() == 1 && w.link.is_some())
        .filter_map(|w| {
            let link = w.link.as_deref().and_then(|l| sk.link(l));
            if link.is_some_and(|l| l.hidden) {
                return None;
            }
            w.pts.first().copied().map(|p| (p, link.is_some_and(|l| l.lost)))
        })
        .collect()
}

/// The control polygons of the control point splines drawn in 3D: each one's control points in
/// order.
pub fn control_polygons(app: &SolveApp) -> Vec<Vec<Vec3>> {
    let st = shown_sketch_world(app);
    let Some(ss) = app.session.active_sketch.and_then(|s| st.sketch(s)) else { return Vec::new() };
    ss.sketch.wires.iter().filter(|w| w.control.is_some()).map(|w| w.fit.clone()).collect()
}

/// Closest point of segment a–b to the ray (o, d).
fn seg_ray_closest(a: Vec3, b: Vec3, o: Vec3, d: Vec3) -> Vec3 {
    let u = b - a;
    let w0 = a - o;
    let (aa, bb, cc) = (u.dot(u), u.dot(d), d.dot(d));
    let (dd, ee) = (u.dot(w0), d.dot(w0));
    let den = aa * cc - bb * bb;
    let s = if den.abs() < 1e-12 { 0.0 } else { ((bb * ee - cc * dd) / den).clamp(0.0, 1.0) };
    a + u * s
}

/// The 3D point under the cursor and what it snapped to: a drawn 3D point, a model vertex, a
/// point on a model edge or face, a sketch point, or the active triad/sketch plane.
pub fn point_at(app: &SolveApp, proj: &Proj, pos: Pos2) -> Option<(Vec3, &'static str)> {
    for (_, _, p) in drawn_points(app) {
        if proj.to_screen(p).is_some_and(|s| s.distance(pos) < 8.0) {
            return Some((p, "Pt"));
        }
    }
    for (p, _) in linked_points(app) {
        if proj.to_screen(p).is_some_and(|s| s.distance(pos) < 8.0) {
            return Some((p, "Pt"));
        }
    }
    let st = crate::open_meshing::session_world(&app.session);
    let ss = app.session.active_sketch.and_then(|s| st.sketch(s))?;
    let line_tool = is_line_tool(app);
    let (triad, manual_triad) = if line_tool { TRIAD.get() } else { (TriadPlane::Xy, false) };
    let anchor = if line_tool { active_line_anchor(app).unwrap_or(ss.plane.origin) } else { ss.plane.origin };
    let target_plane = if line_tool { triad.plane_at(anchor, &ss.plane).unwrap_or(ss.plane) } else { ss.plane };
    let (o, d) = proj.ray(pos);
    for h in pick_3d(app, proj, pos) {
        match h {
            Hit::SketchPoint3d { at, .. } => return Some((at, "Pt")),
            Hit::SketchPoint { sketch, at, .. } => {
                if let Some(source) = st.sketch(sketch) {
                    return Some((source.plane.to_world(at), "Pt"));
                }
            }
            Hit::Vertex { point, .. } => return Some((point, "Vertex")),
            Hit::PointCloudPoint { point, .. } => return Some((point, "Cloud")),
            Hit::Edge { body, index, .. } => {
                let ws = crate::open_meshing::session_world(&app.session);
                let m = ws.body(&body)?.mesh();
                let e = m.edges.get(index)?;
                let best = e
                    .windows(2)
                    .map(|w| seg_ray_closest(w[0], w[1], o, d))
                    .min_by(|p, q| (*p - o).cross(d).len().total_cmp(&(*q - o).cross(d).len()))?;
                return Some((best, "Edge"));
            }
            Hit::Face { point, .. } if !(manual_triad && active_line_anchor(app).is_some()) => return Some((point, "Face")),
            _ => {}
        }
    }
    target_plane.intersect_ray(o, d).map(|w| (w, if manual_triad { triad.label() } else { "Plane" }))
}

/// The sketch-plane coordinates of `p` when it lies on the plane.
fn on_plane(app: &SolveApp, p: Vec3) -> Option<Vec2> {
    let st = crate::open_meshing::session_world(&app.session);
    let ss = app.session.active_sketch.and_then(|s| st.sketch(s))?;
    let q = ss.plane.to_local(p);
    (ss.plane.to_world(q).dist(p) < 1e-6).then_some(q)
}

fn chain() -> Vec<Vec3> {
    CHAIN.with(|c| c.borrow().1.clone())
}

fn set_chain(cmd: Option<&'static str>, pts: Vec<Vec3>) {
    CHAIN.with(|c| *c.borrow_mut() = (cmd, pts));
}

/// The end of a 3D curve of the sketch being edited that is nearest `pos`, within [`END_REACH`]:
/// an end of a curve drawn in 3D or of a model edge included in the sketch.
fn end_at(app: &SolveApp, proj: &Proj, pos: Pos2) -> Option<CurveEnd> {
    let st = crate::open_meshing::session_world(&app.session);
    let sketch = app.session.active_sketch?;
    let ss = st.sketch(sketch)?;
    ss.sketch
        .wires
        .iter()
        .filter(|w| w.pts.len() >= 2 && w.ink_diameter.is_none())
        .flat_map(|w| [(w, WireEnd::Start, w.pts.first()), (w, WireEnd::End, w.pts.last())])
        .filter_map(|(w, end, at)| {
            let at = *at?;
            let away = (proj.to_screen(at)? - pos).length();
            (away < END_REACH).then(|| (away, CurveEnd { sketch, curve: w.id.clone(), end, at }))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, end)| end)
}

/// The end the 3D Blend Curve tool took first, where it is now: its curve may have moved since
/// (an undo, a constraint solved). It is let go when its curve is gone or another sketch is being
/// edited, so the next click takes a first end again.
fn first_end(app: &SolveApp) -> Option<CurveEnd> {
    let first = BLEND_FIRST.with(|f| f.borrow().clone())?;
    let st = crate::open_meshing::session_world(&app.session);
    let ss = if app.session.active_sketch == Some(first.sketch) { st.sketch(first.sketch) } else { None };
    let at = ss.and_then(|ss| {
        let w = ss.sketch.wires.iter().find(|w| w.id == first.curve && w.pts.len() >= 2)?;
        if first.end == WireEnd::Start { w.pts.first().copied() } else { w.pts.last().copied() }
    });
    let now = at.map(|at| CurveEnd { at, ..first });
    BLEND_FIRST.with(|f| f.borrow_mut().clone_from(&now));
    now
}

/// The curve a 3D Blend Curve from `a` to `b` would be, as world points: what the command makes.
fn blend_polyline(app: &SolveApp, a: &CurveEnd, b: &CurveEnd) -> Vec<Vec3> {
    let st = crate::open_meshing::session_world(&app.session);
    let Some(ss) = app.session.active_sketch.and_then(|s| st.sketch(s)) else { return Vec::new() };
    match ss.sketch.blend_control_points((a.curve.as_str(), a.end), (b.curve.as_str(), b.end)) {
        Ok((control, _)) => solidcraft_engine::sketch::control_polyline(&control, CONTROL_DEGREE),
        Err(_) => Vec::new(),
    }
}

/// A click of the 3D Blend Curve tool: the first takes a curve end, the second takes another and
/// makes the curve. The tool stays for the next one.
fn blend_click(app: &mut SolveApp, proj: &Proj, pos: Pos2) {
    let Some(end) = end_at(app, proj, pos) else {
        app.set_status(tr!(app, "sketch.blend_curve3d.no_end"), true);
        return;
    };
    let first = first_end(app);
    BLEND_FIRST.with(|f| *f.borrow_mut() = None);
    match first {
        // A second click on the end just taken (a double-click, say) keeps it.
        Some(first) if first.curve != end.curve || first.end != end.end => {
            let r = app.run(BLEND, json!({"a": first.reference(), "b": end.reference()}));
            report(app, r);
        }
        _ => BLEND_FIRST.with(|f| *f.borrow_mut() = Some(end)),
    }
}

/// The 3D Blend Curve tool's preview: the end taken, the end under the cursor, and the curve a
/// click there would make.
fn blend_preview(app: &SolveApp, painter: &egui::Painter, proj: &Proj) {
    // Drawn straight onto the view: its side's colours (#4146).
    let tk = Tokens::view();
    let stroke = Stroke::new(1.5, tk.sketch_accent);
    let first = first_end(app);
    let hover = BLEND_HOVER.with(|h| h.borrow().clone());
    for end in first.iter().chain(&hover) {
        if let Some(s) = proj.to_screen(end.at) {
            painter.circle_stroke(s, 6.0, stroke);
        }
    }
    if let (Some(a), Some(b)) = (&first, &hover) {
        let curve: Vec<Pos2> = blend_polyline(app, a, b).into_iter().filter_map(|p| proj.to_screen(p)).collect();
        if curve.len() >= 2 {
            painter.add(Shape::line(curve, stroke));
        }
    }
}

/// The pointer moved: remember where a click would put the point.
pub fn on_hover(app: &SolveApp, proj: &Proj, pos: Pos2) {
    let blending = app.tool.as_ref().is_some_and(|t| t.cmd == BLEND) && active(app);
    BLEND_HOVER.with(|h| *h.borrow_mut() = if blending { end_at(app, proj, pos) } else { None });
    if !blending {
        // Another tool, or none: an end taken earlier is forgotten.
        BLEND_FIRST.with(|f| *f.borrow_mut() = None);
    }
    let h = if app.tool.as_ref().is_some_and(|t| takes(t.cmd) || lifts(t.cmd)) && active(app) { point_at(app, proj, pos) } else { None };
    HOVER.with(|x| *x.borrow_mut() = h);
}

/// A click while a drawing tool is active in a 3D sketch (true: handled here).
pub fn on_click(app: &mut SolveApp, tool: &mut Tool, proj: &Proj, pos: Pos2) -> bool {
    if lifts(tool.cmd) && active(app) {
        // On the plane the planar tool takes the click, as in any sketch. The first click off
        // the plane lifts the curve: the points taken so far go with it.
        let Some((p, _)) = point_at(app, proj, pos) else { return false };
        let mut c = if lifted(tool.cmd) {
            chain()
        } else if on_plane(app, p).is_some() {
            return false;
        } else {
            let taken = plane_points(app, tool);
            tool.pts.clear();
            tool.picks.clear();
            crate::sketch_dims::reset(tool);
            taken
        };
        if !repeats(&c, p) {
            c.push(p);
        }
        set_chain(Some(tool.cmd), c);
        return true;
    }
    if tool.cmd == BLEND && active(app) {
        blend_click(app, proj, pos);
        return true;
    }
    if !takes(tool.cmd) || !active(app) {
        return false;
    }
    let Some((p, _)) = point_at(app, proj, pos) else { return true };
    if CHAIN.with(|c| c.borrow().0) != Some(tool.cmd) {
        set_chain(Some(tool.cmd), Vec::new());
    }
    // A second click on the point just taken (a double-click, say) adds nothing to a curve: the
    // commands refuse two neighbouring points that are the same (#22910). The point tools take it.
    if !matches!(tool.cmd, "sketch.point" | "sketch.point3d") && repeats(&chain(), p) {
        return true;
    }
    match tool.cmd {
        "sketch.point" => {
            let r = match on_plane(app, p) {
                Some(q) => app.run("sketch.point", json!({"point": [q.x, q.y]})),
                None => app.run("sketch.point3d", json!({"point": [p.x, p.y, p.z]})),
            };
            report(app, r);
        }
        "sketch.point3d" => {
            // The dedicated 3D Point tool: every click is a world point, and the tool stays.
            let r = app.run("sketch.point3d", json!({"point": [p.x, p.y, p.z]}));
            report(app, r);
        }
        "sketch.line" | "sketch.line3d" => {
            if let Some(start) = chain().last().copied() {
                let st = crate::open_meshing::session_world(&app.session);
                if let Some(ss) = app.session.active_sketch.and_then(|s| st.sketch(s)) {
                    let end = end_for_length(app, tool, ss.plane, start, p);
                    place_line_segment(app, tool, start, end);
                }
            } else {
                set_chain(Some(tool.cmd), vec![p]);
                reset_line_dim_box(tool);
            }
        }
        "sketch.arc.three_point" | "sketch.arc3d" => {
            let mut c = chain();
            c.push(p);
            if c.len() >= 3 {
                // Same click order as the 2D tool: start, end, then a point on the arc.
                let (a, e, t) = (c[0], c[1], c[2]);
                let r = match (on_plane(app, a), on_plane(app, e), on_plane(app, t)) {
                    (Some(qa), Some(qe), Some(qt)) if tool.cmd == "sketch.arc.three_point" => {
                        app.run("sketch.arc.three_point", json!({"start": [qa.x, qa.y], "end": [qe.x, qe.y], "through": [qt.x, qt.y]}))
                    }
                    _ => app.run("sketch.arc3d", json!({"start": [a.x, a.y, a.z], "through": [t.x, t.y, t.z], "end": [e.x, e.y, e.z]})),
                };
                report(app, r);
                c.clear();
            }
            set_chain(Some(tool.cmd), c);
        }
        _ => {
            let mut c = chain();
            c.push(p);
            set_chain(Some(tool.cmd), c);
        }
    }
    true
}

/// Is `p` the point the chain already ends at? The same click gives the very same point.
fn repeats(chain: &[Vec3], p: Vec3) -> bool {
    chain.last() == Some(&p)
}

fn report(app: &mut SolveApp, r: Result<Value, String>) {
    if let Err(e) = r {
        app.set_status(e, true);
    }
}

/// Right-click / Esc while drawing in 3D: a spline is made from its points (a control point
/// spline in 3D needs three), a line chain ends (true: handled here; the tool stays for the next
/// curve).
pub fn finish(app: &mut SolveApp) -> bool {
    if app.tool.as_ref().is_some_and(|t| t.cmd == BLEND) {
        // The 3D Blend Curve tool lets go of the end it took and stays; with none taken, it ends.
        return BLEND_FIRST.with(|f| f.borrow_mut().take()).is_some();
    }
    let (cmd, pts) = CHAIN.with(|c| c.borrow().clone());
    let Some(cmd) = cmd.filter(|c| app.tool.as_ref().is_some_and(|t| t.cmd == *c)) else {
        set_chain(None, Vec::new());
        return false;
    };
    if pts.is_empty() {
        set_chain(None, Vec::new());
        return false;
    }
    if cmd == "sketch.spline.fit_point" && pts.len() >= 2 {
        let r = if pts.iter().all(|p| on_plane(app, *p).is_some()) {
            let q: Vec<Value> = pts.iter().filter_map(|p| on_plane(app, *p)).map(|q| json!([q.x, q.y])).collect();
            app.run("sketch.spline.fit_point", json!({ "points": q }))
        } else {
            let q: Vec<Value> = pts.iter().map(|p| json!([p.x, p.y, p.z])).collect();
            app.run("sketch.spline3d", json!({ "points": q }))
        };
        report(app, r);
    }
    if lifts(cmd) && pts.len() >= 2 {
        // The planar tool's curve left the plane: it is the 3D control point spline.
        let q: Vec<Value> = pts.iter().map(|p| json!([p.x, p.y, p.z])).collect();
        let r = app.run("sketch.spline3d.control_point", json!({ "points": q }));
        // A 3D control point spline is a cubic: the Degree row applies on the plane (#12323).
        if r.is_ok() && app.tool.as_ref().is_some_and(|t| t.spline_degree != 3) {
            app.set_status(tr!(app, "ui.spline_degree_3d_cubic"), false);
        }
        report(app, r);
    }
    // The dedicated 3D tools keep every point as a world point: no on-plane downgrade.
    if matches!(cmd, "sketch.line3d" | "sketch.spline3d" | "sketch.spline3d.control_point") && pts.len() >= 2 {
        let q: Vec<Value> = pts.iter().map(|p| json!([p.x, p.y, p.z])).collect();
        let r = app.run(cmd, json!({ "points": q }));
        report(app, r);
    }
    set_chain(Some(cmd), Vec::new());
    TRIAD.set((TriadPlane::Xy, false));
    true
}

/// Rubber band and snap marker of the curve being drawn in 3D (true: drawn here).
pub fn preview(app: &SolveApp, t: &Tool, painter: &egui::Painter, proj: &Proj) -> bool {
    if t.cmd == BLEND && active(app) {
        blend_preview(app, painter, proj);
        return true;
    }
    let hover = HOVER.with(|h| *h.borrow());
    let st = crate::open_meshing::session_world(&app.session);
    let ss_plane = app.session.active_sketch.and_then(|s| st.sketch(s)).map(|ss| ss.plane);
    let segment_end = line_segment_end(app, t);
    let shown_hover = match (hover, segment_end) {
        (Some((_, label)), Some((_, end))) => Some((end, label)),
        _ => hover,
    };
    // The planar Control Point Spline tool draws its own preview until its curve has left the
    // plane, or the cursor is where a click would lift it.
    let lifting = lifts(t.cmd) && active(app) && (lifted(t.cmd) || shown_hover.is_some_and(|(h, _)| on_plane(app, h).is_none()));
    if !lifting && (!takes(t.cmd) || !active(app)) {
        return false;
    }
    // Drawn straight onto the view: its side's colours (#4146).
    let tk = Tokens::view();
    let stroke = Stroke::new(1.5, tk.sketch_accent);
    let pts = if lifts(t.cmd) && !lifted(t.cmd) {
        plane_points(app, t)
    } else if CHAIN.with(|c| c.borrow().0) == Some(t.cmd) {
        chain()
    } else {
        Vec::new()
    };
    if is_line_tool(app)
        && let Some(sketch_plane) = ss_plane
        && let Some(anchor) = pts.last().copied().or(Some(sketch_plane.origin))
    {
        paint_triad(painter, proj, anchor, &sketch_plane, TRIAD.get().0, !pts.is_empty());
    }
    let mut all: Vec<Pos2> = pts.iter().filter_map(|p| proj.to_screen(*p)).collect();
    if let Some((h, label)) = shown_hover
        && let Some(s) = proj.to_screen(h)
    {
        if t.cmd != "sketch.point" && !pts.is_empty() {
            all.push(s);
        }
        painter.circle_stroke(s, if label == "Plane" { 3.0 } else { 6.0 }, stroke);
        if label != "Plane" {
            painter.text(
                s + vec2(10.0, -14.0),
                egui::Align2::LEFT_BOTTOM,
                label,
                egui::FontId::proportional(solidcraft_theme::Tokens::get().font_micro),
                tk.text,
            );
        }
        painter.text(
            crate::tool_cursor::readout_at(painter, proj.rect, s),
            egui::Align2::LEFT_TOP,
            format!("{}, {}, {}", crate::prefs::show_mm(app, h.x, 1), crate::prefs::show_mm(app, h.y, 1), crate::prefs::show_mm(app, h.z, 1)),
            egui::FontId::proportional(solidcraft_theme::Tokens::get().font_small),
            tk.text_dim,
        );
    }
    if matches!(t.cmd, "sketch.arc.three_point" | "sketch.arc3d") && pts.len() == 2 {
        // The arc the third click would finish: from the first point to the second, through the cursor.
        let poly = match hover.map(|(h, _)| h) {
            Some(h) => match solidcraft_engine::sketch::arc_from_3_points(pts[0], h, pts[1]) {
                Some(a) => solidcraft_engine::sketch::arc_polyline(&a, 0.2),
                None => vec![pts[0], h, pts[1]],
            },
            None => vec![pts[0], pts[1]],
        };
        let screen: Vec<Pos2> = poly.into_iter().filter_map(|p| proj.to_screen(p)).collect();
        painter.add(Shape::line(screen, stroke));
    } else if control_tool(t.cmd) && all.len() >= 2 {
        // The control polygon through the points clicked and the cursor, dashed, and the curve
        // they shape (two points: the polygon's one leg is the curve).
        let mut w: Vec<Vec3> = pts.clone();
        if let Some((h, _)) = hover {
            w.push(h);
        }
        let poly: Vec<Pos2> = solidcraft_engine::sketch::control_polyline(&w, CONTROL_DEGREE).into_iter().filter_map(|p| proj.to_screen(p)).collect();
        if poly.len() >= 2 && w.len() >= 3 {
            painter.extend(crate::ui_kit::dashed_line(&all, painter.clip_rect(), Stroke::new(1.0, tk.rubber_band), 4.0, 3.0));
            painter.add(Shape::line(poly, stroke));
        } else {
            painter.add(Shape::line(all, stroke));
        }
    } else if matches!(t.cmd, "sketch.spline.fit_point" | "sketch.spline3d") && all.len() >= 2 {
        let mut w: Vec<Vec3> = pts.clone();
        if let Some((h, _)) = hover {
            w.push(h);
        }
        let poly: Vec<Pos2> = solidcraft_engine::sketch::fit_polyline(&w).into_iter().filter_map(|p| proj.to_screen(p)).collect();
        painter.add(Shape::line(poly, stroke));
    } else {
        painter.add(Shape::line(all, stroke));
    }
    true
}

/// Draw the XYZ triad at `anchor` highlighting the active `TriadPlane` (`XY`, `YZ`, or `XZ`).
fn paint_triad(painter: &egui::Painter, proj: &Proj, anchor: Vec3, sketch_plane: &Plane, triad: TriadPlane, show_active_quad: bool) {
    crate::scenario::publish_count(
        "sketch3d:triad_plane",
        match triad {
            TriadPlane::Xy => 0.0,
            TriadPlane::Yz => 1.0,
            TriadPlane::Xz => 2.0,
        },
    );
    let Some(base) = proj.to_screen(anchor) else { return };
    if !base.is_finite() {
        return;
    }
    let axes = solidcraft_engine::sketch::triad_frame_axes(sketch_plane);
    // Screen-consistent world arm length (~28 px at `anchor`).
    let px_step = axes.into_iter().filter_map(|d| proj.to_screen(anchor + d).map(|p| (p - base).length())).fold(0.0_f32, f32::max);
    if px_step <= 1e-4 {
        return;
    }
    let arm = 28.0 / f64::from(px_step);
    let tk = Tokens::get();
    let active_axes = match triad {
        TriadPlane::Xy => [true, true, false],
        TriadPlane::Yz => [false, true, true],
        TriadPlane::Xz => [true, false, true],
    };
    let axis_cols = [tk.axis_x, tk.axis_y, tk.axis_z];
    if show_active_quad {
        let (u, v, _) = triad.axes(sketch_plane);
        let qpts: Vec<Pos2> = [anchor, anchor + u * (arm * 0.7), anchor + (u + v) * (arm * 0.7), anchor + v * (arm * 0.7)]
            .into_iter()
            .filter_map(|w| proj.to_screen(w))
            .collect();
        if qpts.len() == 4 {
            painter.add(Shape::convex_polygon(qpts.clone(), tk.accent.gamma_multiply(0.14), Stroke::new(1.0, tk.accent.gamma_multiply(0.65))));
        }
        for (axis, (col, on)) in axes.into_iter().zip(axis_cols.into_iter().zip(active_axes)) {
            if let Some(tip) = proj.to_screen(anchor + axis * arm) {
                let c = if on { col } else { col.gamma_multiply(0.35) };
                painter.line_segment([base, tip], Stroke::new(if on { 2.0 } else { 1.0 }, c));
            }
        }
        if let Some(badge) = proj.to_screen(anchor + (u + v) * (arm * 0.8)) {
            painter.text(badge, egui::Align2::CENTER_CENTER, triad.label(), egui::FontId::proportional(tk.font_micro), tk.accent);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Dragging drawn points

/// The drawn 3D point under `pos`: (wire id, fit index, point).
pub(crate) fn drawn_at(app: &SolveApp, proj: &Proj, pos: Pos2) -> Option<(String, usize, Vec3)> {
    drawn_points(app).into_iter().find(|(_, _, p)| proj.to_screen(*p).is_some_and(|s| s.distance(pos) < 8.0))
}

/// The selected drawn point and where it is now.
pub(crate) fn selected(app: &SolveApp) -> Option<(String, usize, Vec3)> {
    let (w, i) = SELECTED.with(|t| t.borrow().clone())?;
    drawn_points(app).into_iter().find(|(id, k, _)| *id == w && *k == i)
}

fn unit(v: egui::Vec2) -> Option<egui::Vec2> {
    (v.length() > 1e-3).then(|| v / v.length())
}

/// The selected point's arrows (sketch_move_classic only): (axis or None for the square, tip, base).
fn handles(app: &SolveApp, proj: &Proj) -> Vec<(Option<Vec3>, Pos2, Pos2)> {
    if !app.preferences.sketch_move_classic {
        return Vec::new();
    }
    let Some((_, _, p)) = selected(app) else { return Vec::new() };
    let Some(base) = proj.to_screen(p) else { return Vec::new() };
    let mut out = Vec::new();
    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
        if let Some(t) = proj.to_screen(p + axis)
            && let Some(dir) = unit(t - base)
        {
            out.push((Some(axis), base + dir * ARROW, base));
        }
    }
    out.push((None, base + vec2(14.0, -14.0), base));
    out
}

/// A click without a tool: a drawn 3D point is selected (true: handled).
pub fn click(app: &mut SolveApp, proj: &Proj, pos: Pos2) -> bool {
    if handles(app, proj).iter().any(|(_, tip, _)| tip.distance(pos) < 9.0) {
        return true;
    }
    let hit = if active(app) { drawn_at(app, proj, pos) } else { None };
    SELECTED.with(|t| *t.borrow_mut() = hit.as_ref().map(|(w, i, _)| (w.clone(), *i)));
    let Some((w, _, p)) = hit else { return false };
    let how = if app.preferences.sketch_move_classic {
        "drag an arrow (X, Y, Z) or the square (in the sketch plane)"
    } else {
        "drag it to move it parallel to the sketch plane, or use Move/Copy to move it along X, Y or Z"
    };
    app.set_tool_hint(format!(
        "{w} at {}, {}, {}: {how}; Delete removes it",
        crate::prefs::show_mm(app, p.x, 1),
        crate::prefs::show_mm(app, p.y, 1),
        crate::prefs::show_mm(app, p.z, 1)
    ));
    true
}

/// The selected drawn curve, for Delete.
pub fn delete_selected(app: &mut SolveApp) -> bool {
    let Some((w, _)) = SELECTED.with(|t| t.borrow_mut().take()) else { return false };
    let r = app.run("sketch.delete", json!({ "entities": [w] }));
    report(app, r);
    true
}

/// A drag in progress: its axis or plane, the undo depth when it began and the pointer's offset.
#[derive(Clone, Copy)]
struct Drag {
    axis: Option<Vec3>,
    depth: usize,
    grab: Vec3,
}

/// A drag starting on a drawn 3D point (true: taken).
pub fn drag_start(app: &SolveApp, proj: &Proj, press: Pos2) -> bool {
    if !active(app) {
        return false;
    }
    let (axis, p) = if app.preferences.sketch_move_classic {
        let Some((axis, _, _)) = handles(app, proj).into_iter().find(|(_, tip, _)| tip.distance(press) < 9.0) else { return false };
        let Some((_, _, p)) = selected(app) else { return false };
        (axis, p)
    } else {
        let Some((w, i, p)) = drawn_at(app, proj, press) else { return false };
        SELECTED.with(|t| *t.borrow_mut() = Some((w, i)));
        (None, p)
    };
    let grab = target(app, proj, press, axis, p).map(|g| p - g).unwrap_or(Vec3::ZERO);
    DRAG.with(|d| *d.borrow_mut() = Some(Drag { axis, depth: app.session.undo.len(), grab }));
    true
}

/// Where the pointer puts the point: along `axis` through `p`, or in the plane through `p`
/// parallel to the sketch plane.
fn target(app: &SolveApp, proj: &Proj, pos: Pos2, axis: Option<Vec3>, p: Vec3) -> Option<Vec3> {
    let (o, d) = proj.ray(pos);
    if let Some(u) = axis {
        let w0 = p - o;
        let (a, b, c) = (u.dot(u), u.dot(d), d.dot(d));
        let den = a * c - b * b;
        return (den.abs() >= 1e-12).then(|| p + u * ((b * d.dot(w0) - c * u.dot(w0)) / den));
    }
    let st = crate::open_meshing::session_world(&app.session);
    let n = app.session.active_sketch.and_then(|s| st.sketch(s))?.plane.normal();
    let den = d.dot(n);
    (den.abs() > 1e-12).then(|| o + d * ((p - o).dot(n) / den))
}

pub fn dragging() -> bool {
    DRAG.with(|d| d.borrow().is_some())
}

pub fn drag_to(app: &mut SolveApp, proj: &Proj, pos: Pos2) {
    let Some(Drag { axis, depth, grab }) = DRAG.with(|d| *d.borrow()) else { return };
    let Some((w, i, p)) = selected(app) else { return };
    let Some(to) = target(app, proj, pos, axis, p).map(|t| t + grab) else { return };
    if app.session.execute("sketch.move3d", &json!({"wire": w, "index": i, "to": [to.x, to.y, to.z]})).is_ok() {
        app.session.undo.truncate(depth + 1);
    }
}

pub fn drag_end() {
    DRAG.with(|d| *d.borrow_mut() = None);
}

/// Draw the drawn 3D points (the selected one in the accent colour).
pub fn show(app: &SolveApp, painter: &egui::Painter, proj: &Proj) {
    if app.session.active_sketch.is_none() || crate::brush_3d::active(app) {
        return;
    }
    // Drawn straight onto the view: its side's colours (#4146).
    let tk = Tokens::view();
    // A control point spline's control polygon, under its points: which points shape which curve.
    for polygon in control_polygons(app) {
        let legs: Vec<Pos2> = polygon.iter().filter_map(|p| proj.to_screen(*p)).collect();
        if legs.len() == polygon.len() {
            painter.extend(crate::ui_kit::dashed_line(&legs, painter.clip_rect(), Stroke::new(1.0, tk.rubber_band), 4.0, 3.0));
        }
    }
    let sel = SELECTED.with(|t| t.borrow().clone());
    for (w, i, p) in drawn_points(app) {
        if let Some(s) = proj.to_screen(p) {
            let on = sel.as_ref().is_some_and(|(sw, si)| *sw == w && *si == i);
            painter.rect_filled(Rect::from_center_size(s, vec2(6.0, 6.0)), 0.0, if on { tk.accent } else { tk.sketch_point_free });
        }
    }
    for (p, lost) in linked_points(app) {
        if let Some(s) = proj.to_screen(p) {
            painter.rect_filled(Rect::from_center_size(s, vec2(6.0, 6.0)), 0.0, if lost { tk.sketch_lost } else { tk.sketch_projected });
        }
    }
    if !active(app) {
        return;
    }
    for (name, tip) in handle_points(app, proj) {
        crate::scenario::publish_handle(&format!("triad_{name}"), tip);
    }
    for (axis, tip, base) in handles(app, proj) {
        match axis {
            Some(a) => {
                let col = if a == Vec3::X {
                    tk.axis_x
                } else if a == Vec3::Y {
                    tk.axis_y
                } else {
                    tk.axis_z
                };
                painter.line_segment([base, tip], Stroke::new(2.0, col));
                if let Some(dir) = unit(tip - base) {
                    let n = vec2(-dir.y, dir.x);
                    painter.add(Shape::convex_polygon(vec![tip + dir * 8.0, tip + n * 4.0, tip - n * 4.0], col, Stroke::NONE));
                }
            }
            None => {
                painter.rect_stroke(Rect::from_center_size(tip, vec2(10.0, 10.0)), 0.0, Stroke::new(1.5, tk.accent), egui::StrokeKind::Inside);
            }
        }
    }
}

/// Test hook: screen positions of a clicked point's arrows (axis name or "plane", tip).
pub fn handle_points(app: &SolveApp, proj: &Proj) -> Vec<(&'static str, Pos2)> {
    handles(app, proj)
        .into_iter()
        .map(|(a, tip, _)| {
            let name = match a {
                Some(v) if v == Vec3::X => "x",
                Some(v) if v == Vec3::Y => "y",
                Some(_) => "z",
                None => "plane",
            };
            (name, tip)
        })
        .collect()
}
