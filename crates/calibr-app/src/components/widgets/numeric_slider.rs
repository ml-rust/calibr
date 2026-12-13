//! Custom Blitz [`NumericSlider`] primitive with pointer-capture track, thumb,
//! paired numeric input, and unit badge.

use std::rc::Rc;

use blitz_traits::events::BlitzPointerId;
use dioxus_native::NodeHandle;
use dioxus_native::prelude::dioxus_html::input_data::keyboard_types::{
    Key as KbKey, NamedKey as KbNamedKey,
};
use dioxus_native::prelude::*;

use crate::state::StudioState;

const DEFAULT_TRACK_WIDTH_PX: f64 = 120.0;

/// Clamps `value` to `[min, max]` and snaps it to the nearest `step` increment from `min`.
#[must_use]
pub fn clamp_and_snap_value(value: f64, min: f64, max: f64, step: f64) -> f64 {
    let lo = if min.is_finite() { min } else { 0.0 };
    let hi = if max.is_finite() { max } else { lo };
    let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
    if !value.is_finite() {
        return lo;
    }
    let clamped = value.clamp(lo, hi);
    let snapped = if step.is_finite() && step > 0.0 {
        let steps = ((clamped - lo) / step).round();
        (lo + steps * step).clamp(lo, hi)
    } else {
        clamped
    };
    if snapped == 0.0 { 0.0 } else { snapped }
}

/// Maps `value` in `[min, max]` to a normalized fraction in `0.0..=1.0`.
#[must_use]
pub fn value_to_fraction(value: f64, min: f64, max: f64) -> f64 {
    if !value.is_finite() || !min.is_finite() || !max.is_finite() {
        return 0.0;
    }
    let span = max - min;
    if span.abs() <= f64::EPSILON {
        return 0.0;
    }
    ((value - min) / span).clamp(0.0, 1.0)
}

/// Converts a normalized fraction in `0.0..=1.0` to a clamped, step-snapped value in `[min, max]`.
#[must_use]
pub fn fraction_to_value(fraction: f64, min: f64, max: f64, step: f64) -> f64 {
    let lo = if min.is_finite() { min } else { 0.0 };
    let hi = if max.is_finite() { max } else { lo };
    let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
    let f = if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    };
    clamp_and_snap_value(lo + f * (hi - lo), lo, hi, step)
}

/// Formats `value` cleanly according to `precision` or `step`.
#[must_use]
pub fn format_slider_value(value: f64, step: f64, precision: Option<usize>) -> String {
    let decimals = precision.unwrap_or_else(|| {
        if !step.is_finite() || step <= 0.0 {
            2
        } else if step >= 1.0 && (step - step.round()).abs() < 1e-6 {
            0
        } else if step >= 0.1 {
            1
        } else {
            2
        }
    });
    let safe = if value.is_finite() { value } else { 0.0 };
    format!("{safe:.decimals$}")
}

/// Props for [`NumericSlider`].
#[derive(Props, Clone, PartialEq)]
pub struct NumericSliderProps {
    /// Stable semantic ID prefix for the slider and its paired numeric input.
    pub id: String,
    /// Human-readable field label shown above or beside the slider.
    pub label: String,
    /// Current numeric value.
    pub value: f64,
    /// Minimum allowed value.
    pub min: f64,
    /// Maximum allowed value.
    pub max: f64,
    /// Step increment used for snapping (`<= 0.0` disables snapping).
    pub step: f64,
    /// Unit badge text (e.g. `"mm"`, `"°"`, `"EV"`). Pass `""` to omit the badge.
    #[props(default = "")]
    pub unit: &'static str,
    /// Callback invoked continuously during track scrubbing or typing.
    pub on_preview: EventHandler<f64>,
    /// Callback invoked once when a drag finishes or numeric input is committed.
    pub on_commit: EventHandler<f64>,
    /// Disables track scrubbing and text editing when `true`.
    #[props(default)]
    pub disabled: bool,
    /// Optional explicit decimal precision for formatting.
    #[props(default)]
    pub precision: Option<usize>,
}

fn pointer_x_to_value(x_px: f64, width_px: f64, min: f64, max: f64, step: f64) -> f64 {
    let w = if width_px.is_finite() && width_px > 1.0 {
        width_px
    } else {
        DEFAULT_TRACK_WIDTH_PX
    };
    let frac = (x_px / w).clamp(0.0, 1.0);
    fraction_to_value(frac, min, max, step)
}

/// Pointer-capture slider track + thumb paired with an inset numeric input and unit badge.
#[component]
pub fn NumericSlider(props: NumericSliderProps) -> Element {
    let state_ctx = try_consume_context::<Signal<StudioState>>();
    let mut track_mounted = use_signal(|| None::<Rc<MountedData>>);
    let mut track_width = use_signal(|| DEFAULT_TRACK_WIDTH_PX);
    let mut dragging = use_signal(|| false);
    let mut editing = use_signal(|| false);

    let snapped_prop = clamp_and_snap_value(props.value, props.min, props.max, props.step);
    let formatted_prop = format_slider_value(snapped_prop, props.step, props.precision);

    let mut draft_value = use_signal(|| snapped_prop);
    let mut input_text = use_signal(|| formatted_prop.clone());

    if !*dragging.read() && !*editing.read() {
        if (*draft_value.read() - snapped_prop).abs() > 1e-9 {
            draft_value.set(snapped_prop);
        }
        if *input_text.read() != formatted_prop {
            input_text.set(formatted_prop);
        }
    }

    let active_value = if *dragging.read() {
        *draft_value.read()
    } else {
        snapped_prop
    };
    let pct = value_to_fraction(active_value, props.min, props.max) * 100.0;
    let display_text = input_text.read().clone();

    let min = props.min;
    let max = props.max;
    let step = props.step;
    let precision = props.precision;
    let disabled = props.disabled;
    let on_preview = props.on_preview;
    let on_commit = props.on_commit;

    rsx! {
        div {
            id: "{props.id}",
            class: if disabled { "numeric-slider disabled" } else { "numeric-slider" },
            div { class: "numeric-slider-header",
                span { class: "field-label", "{props.label}" }
                div { class: "numeric-slider-input-group",
                    input {
                        id: "{props.id}.input",
                        class: "numeric-slider-input mono",
                        r#type: "text",
                        disabled: disabled,
                        value: "{display_text}",
                        onfocus: move |_| {
                            if let Some(mut s) = state_ctx {
                                s.write().text_input_focused = true;
                            }
                            editing.set(true);
                        },
                        onblur: move |_| {
                            if let Some(mut s) = state_ctx {
                                s.write().text_input_focused = false;
                            }
                            editing.set(false);
                            let parsed = input_text.read().trim().parse::<f64>();
                            if let Ok(parsed) = parsed
                                && parsed.is_finite()
                            {
                                let next = clamp_and_snap_value(parsed, min, max, step);
                                draft_value.set(next);
                                input_text.set(format_slider_value(next, step, precision));
                                on_commit.call(next);
                            } else {
                                input_text.set(format_slider_value(snapped_prop, step, precision));
                            }
                        },
                        oninput: move |evt: FormEvent| {
                            if disabled {
                                return;
                            }
                            let val = evt.value();
                            input_text.set(val.clone());
                            if let Ok(parsed) = val.trim().parse::<f64>()
                                && parsed.is_finite()
                            {
                                let next = clamp_and_snap_value(parsed, min, max, step);
                                draft_value.set(next);
                                on_preview.call(next);
                            }
                        },
                        onkeydown: move |evt: KeyboardEvent| {
                            match evt.key() {
                                KbKey::Named(KbNamedKey::Enter) => {
                                    evt.prevent_default();
                                    let parsed = input_text.read().trim().parse::<f64>();
                                    if let Ok(parsed) = parsed
                                        && parsed.is_finite()
                                    {
                                        let next = clamp_and_snap_value(parsed, min, max, step);
                                        draft_value.set(next);
                                        input_text.set(format_slider_value(next, step, precision));
                                        editing.set(false);
                                        on_commit.call(next);
                                    }
                                }
                                KbKey::Named(KbNamedKey::Escape) => {
                                    evt.prevent_default();
                                    editing.set(false);
                                    draft_value.set(snapped_prop);
                                    input_text.set(format_slider_value(snapped_prop, step, precision));
                                }
                                _ => {}
                            }
                        },
                    }
                    if !props.unit.is_empty() {
                        span { class: "numeric-slider-unit mono", "{props.unit}" }
                    }
                }
            }
            div {
                id: "{props.id}.track",
                class: "numeric-slider-hit",
                onmounted: move |evt| {
                    let data = evt.data();
                    track_mounted.set(Some(data.clone()));
                    dioxus_native::prelude::spawn(async move {
                        if let Ok(rect) = data.get_client_rect().await
                            && rect.size.width.is_finite()
                            && rect.size.width > 1.0
                        {
                            track_width.set(rect.size.width);
                        }
                    });
                },
                onresize: move |evt| {
                    if let Ok(sz) = evt.get_border_box_size()
                        && sz.width.is_finite()
                        && sz.width > 1.0
                    {
                        track_width.set(sz.width);
                    }
                },
                onpointerdown: move |evt: PointerEvent| {
                    if disabled {
                        return;
                    }
                    if let Some(ref handle) = *track_mounted.read()
                        && let Some(nh) = handle.downcast::<NodeHandle>()
                        && let Some(pid) = BlitzPointerId::from_i32(evt.pointer_id())
                    {
                        let _ = nh.set_pointer_capture(pid);
                    }
                    let w = *track_width.read();
                    let next = pointer_x_to_value(evt.element_coordinates().x, w, min, max, step);
                    dragging.set(true);
                    draft_value.set(next);
                    input_text.set(format_slider_value(next, step, precision));
                    on_preview.call(next);
                },
                onpointermove: move |evt: PointerEvent| {
                    if disabled || !*dragging.read() {
                        return;
                    }
                    let w = *track_width.read();
                    let next = pointer_x_to_value(evt.element_coordinates().x, w, min, max, step);
                    draft_value.set(next);
                    input_text.set(format_slider_value(next, step, precision));
                    on_preview.call(next);
                },
                onpointerup: move |evt: PointerEvent| {
                    if !*dragging.read() {
                        return;
                    }
                    if let Some(ref handle) = *track_mounted.read()
                        && let Some(nh) = handle.downcast::<NodeHandle>()
                        && let Some(pid) = BlitzPointerId::from_i32(evt.pointer_id())
                    {
                        let _ = nh.release_pointer_capture(pid);
                    }
                    let w = *track_width.read();
                    let next = pointer_x_to_value(evt.element_coordinates().x, w, min, max, step);
                    dragging.set(false);
                    draft_value.set(next);
                    input_text.set(format_slider_value(next, step, precision));
                    on_commit.call(next);
                },
                div { class: "numeric-slider-track",
                    div {
                        class: "numeric-slider-fill",
                        style: "width: {pct:.2}%;",
                    }
                    div {
                        class: "numeric-slider-thumb",
                        style: "left: {pct:.2}%;",
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{clamp_and_snap_value, fraction_to_value, value_to_fraction};

    #[test]
    fn value_to_fraction_maps_and_clamps_range() {
        assert!((value_to_fraction(0.0, 0.0, 360.0) - 0.0).abs() < 1e-12);
        assert!((value_to_fraction(180.0, 0.0, 360.0) - 0.5).abs() < 1e-12);
        assert!((value_to_fraction(360.0, 0.0, 360.0) - 1.0).abs() < 1e-12);
        assert!((value_to_fraction(-20.0, 0.0, 360.0) - 0.0).abs() < 1e-12);
        assert!((value_to_fraction(500.0, 0.0, 360.0) - 1.0).abs() < 1e-12);
        assert!((value_to_fraction(5.0, 5.0, 5.0) - 0.0).abs() < 1e-12);
    }

    #[test]
    fn clamp_and_snap_value_handles_bounds_and_step_snapping() {
        assert!((clamp_and_snap_value(17.2, 0.0, 360.0, 5.0) - 15.0).abs() < 1e-12);
        assert!((clamp_and_snap_value(18.0, 0.0, 360.0, 5.0) - 20.0).abs() < 1e-12);
        assert!((clamp_and_snap_value(-10.0, 0.0, 360.0, 5.0) - 0.0).abs() < 1e-12);
        assert!((clamp_and_snap_value(999.0, 0.0, 360.0, 5.0) - 360.0).abs() < 1e-12);
        assert!((clamp_and_snap_value(1.03, 0.2, 3.0, 0.05) - 1.05).abs() < 1e-9);
        assert!((clamp_and_snap_value(f64::NAN, 0.2, 3.0, 0.05) - 0.2).abs() < 1e-9);
    }

    #[test]
    fn fraction_to_value_round_trips_with_snapping() {
        let v = fraction_to_value(0.5, 0.0, 360.0, 5.0);
        assert!((v - 180.0).abs() < 1e-12);
        assert!((fraction_to_value(-0.5, 0.2, 3.0, 0.05) - 0.2).abs() < 1e-9);
        assert!((fraction_to_value(1.5, 0.2, 3.0, 0.05) - 3.0).abs() < 1e-9);
    }
}
