//! Local/BYOK MCP JSON-RPC 2.0 tool router, `.calibr` CST Language Server,
//! 3D visual Git diff engine, and IDF 3.0 ECAD interchange for Calibr.

pub mod commands;
pub mod diff;
pub mod error;
pub mod idf;
pub mod lsp;
pub mod macro_runner;
pub mod mcp;
pub mod optimize;

pub use commands::{
    CadCommand, CadCommandExecutor, CadCommandMeta, CadCommandResult, CadHygieneReport,
    HeadlessViewportHost, ViewportHost, all_command_metadata,
};
pub use diff::{
    BodyDiff, DiffStatus, DiffSummary, FeatureDiff, ModelDiff, ParamDiff, diff_documents,
    diff_evaluations, preview_patch_diff,
};
pub use error::AiError;
pub use idf::{
    IdfBoard, IdfBoardOutline, IdfDrilledHole, IdfFootprint, IdfKeepout, IdfPlacement, IdfUnit,
    idf_to_cst_document, parse_idf_emn, parse_idf_emp, write_idf_emn, write_idf_emp,
};
pub use lsp::{
    LspCompletion, LspDiagnostic, LspPosition, LspRange, LspServer, LspSymbol, complete_at,
    diagnose_document, document_symbols, hover_at,
};
pub use macro_runner::{
    MAX_MACRO_STEPS, MacroExecutionReport, MacroExportRequest, MacroProgram, MacroStep,
    execute_macro_program, parse_macro_script, run_macro_script,
};
pub use mcp::{
    ApplyPatchResponse, BodyMassReport, ComputeMassReport, MassPropertiesDto, McpServer,
    McpToolSpec, ResolvedParamDto,
};
pub use optimize::{
    DEFAULT_OPTIMIZE_MAX_ITERATIONS, DEFAULT_OPTIMIZE_MIN_FOS, FeaMetricSnapshot,
    MAX_OPTIMIZE_ITERATIONS, MIN_OPTIMIZE_ITERATIONS, OptimizeGoal, OptimizeGoalCheck,
    OptimizeIteration, OptimizeOutcome, parse_optimize_goal_from_prompt,
};
