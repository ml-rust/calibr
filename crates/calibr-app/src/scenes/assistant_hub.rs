//! A18 through A20 assistant chat, assistant settings, and start hub scenes.

use calibr::view::{DiffHighlight, ThemeMode};

use super::ShotSpec;
use super::showcase_a1::shot_a01_dark_bracket;
use crate::document::upsert_param_patch;
use crate::error::AppError;
use crate::settings::PopupGeometry;
use crate::state::{
    ConnectionStatus, CopilotMessage, CopilotPendingPatch, CopilotTab, StudioState, ToolTraceEntry,
};

pub(super) fn shot_a18_dark_assistant_chat() -> Result<ShotSpec, AppError> {
    let mut state = shot_a01_dark_bracket()?.state;
    state.selection_label = "Face #4 · Mounting Flange".to_owned();
    state.copilot.open = true;
    state.copilot.active_tab = CopilotTab::Chat;
    state.copilot.popup = PopupGeometry {
        x: 848.0,
        y: 186.0,
        width: 380.0,
        height: 596.0,
        open: true,
        docked_right: true,
    };
    state.copilot.messages = vec![
        CopilotMessage {
            is_user: true,
            text: "@selection Check DFM wall thickness and reinforce mounting flange to 18 mm."
                .to_owned(),
            tool_traces: Vec::new(),
            traces_expanded: false,
            turn_elapsed_ms: None,
        },
        CopilotMessage {
            is_user: false,
            text: "### Flange Reinforcement Ready\n\nAudited **18 faces** via `calibr.review.dfm` and staged a dry-run update:\n\n| Metric | Before | After |\n| --- | --- | --- |\n| Flange Height | `16.0 mm` | `18.0 mm` |\n| Min Wall | `4.0 mm` | `4.0 mm` |\n| Safety Factor | `2.4` | `3.1` |\n\n- Zero critical DFM warnings\n- Single atomic `Ctrl+Z` commit"
                .to_owned(),
            tool_traces: vec![ToolTraceEntry {
                tool: "calibr.review.dfm".to_owned(),
                detail: r#"{"dry_run":true,"target":"@selection"}"#.to_owned(),
                done: true,
                ok: true,
                elapsed_ms: 14,
                summary: "18 faces checked · 0 critical warnings".to_owned(),
                expanded: false,
            }],
            traces_expanded: false,
            turn_elapsed_ms: Some(1800),
        },
    ];
    for body in state.scene.bodies.values_mut() {
        body.diff_highlight = DiffHighlight::Added;
    }
    state.copilot.pending_patch = Some(CopilotPendingPatch {
        title: "Reinforce Mounting Flange".to_owned(),
        summary: "Update flange_h from 16.0 mm → 18.0 mm (1 Ctrl+Z step)".to_owned(),
        patch: upsert_param_patch("height", "18 mm"),
        volume_delta_mm3: 6420.5,
        mass_delta_g: 17.34,
        dfm_delta: "0 warnings · min wall 4.0 mm".to_owned(),
        sf_delta: "SF 2.4 → 3.1 (+29%)".to_owned(),
        fea_comparison: None,
        doc_revision: state.scene_revision,
        expected_doc_hash: state.history.doc.content_hash().to_hex(),
        revision_conflict: false,
    });

    Ok(ShotSpec {
        id: "A18_dark_assistant_chat",
        part: "A",
        theme: ThemeMode::Dark,
        filename: "showcase/A18_dark_assistant_chat.png",
        description: "Floating Assistant popup on Chat tab over intact 3D viewport with @selection chip, completed tool pill, and 3D ghost-diff approval card",
        state,
    })
}

pub(super) fn shot_a19_dark_assistant_settings() -> Result<ShotSpec, AppError> {
    let mut state = shot_a01_dark_bracket()?.state;
    state.copilot.open = true;
    state.copilot.active_tab = CopilotTab::Settings;
    state.copilot.popup = PopupGeometry {
        x: 848.0,
        y: 186.0,
        width: 380.0,
        height: 596.0,
        open: true,
        docked_right: true,
    };
    state.copilot.settings.active_profile_id = "ollama_cloud".to_owned();
    if let Some(profile) = state.copilot.settings.profiles.get_mut("ollama_cloud") {
        profile.api_key = "ol_cloud_demo_masked_sM5P".to_owned();
    }
    state.copilot.api_key_editing = false;
    state.copilot.connection_status = ConnectionStatus::Connected {
        status_code: 200,
        latency_ms: 142,
        message: "Connected (200 OK · 142 ms)".to_owned(),
    };

    Ok(ShotSpec {
        id: "A19_dark_assistant_settings",
        part: "A",
        theme: ThemeMode::Dark,
        filename: "showcase/A19_dark_assistant_settings.png",
        description: "Floating Assistant popup on Settings tab with Ollama Cloud preset, masked API key, and green Connected (200 OK · 142 ms) badge",
        state,
    })
}

pub(super) fn shot_a20_light_start_hub() -> Result<ShotSpec, AppError> {
    let mut state = StudioState::with_start_hub();
    state.theme = ThemeMode::Light;
    state.scene.theme = ThemeMode::Light;
    state.show_start_hub = true;
    state.recent_files = vec![
        "machined_bracket.calibr".to_owned(),
        "bearing_housing_v2.step".to_owned(),
        "sheet_metal_enclosure.calibr".to_owned(),
    ];

    Ok(ShotSpec {
        id: "A20_light_start_hub",
        part: "A",
        theme: ThemeMode::Light,
        filename: "showcase/A20_light_start_hub.png",
        description: "Start Hub overlay with New Document templates, Curated Samples, Interactive Tutorials, and Recent Files",
        state,
    })
}
