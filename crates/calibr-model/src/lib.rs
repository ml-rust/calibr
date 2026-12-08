//! Canonical parametric CST IR, multi-body/configuration feature DAG,
//! persistent topological naming, and optional local cache for Calibr.

pub mod config;
pub mod cst;
pub mod dag;
pub mod error;
pub mod expr;
pub mod ids;
#[cfg(not(target_arch = "wasm32"))]
pub mod io;
pub mod lifecycle;
pub mod patch;
pub mod ptn;
#[cfg(feature = "store")]
pub mod store;
pub mod units;

pub use config::{Configuration, FamilyTable, ResolvedModelState};
pub use cst::{
    BodyDecl, ComponentDecl, ConfigDecl, CstDocument, CstItem, DocumentHeader, ExternalLinkDecl,
    FeatureDecl, HeaderDirective, HeaderLine, MateDecl, ModelStateDecl, ParamDecl, RawSpan, Trivia,
    TriviaKind,
};
pub use dag::{BodyRecord, EvaluationPlan, FeatureDag, FeatureNode, RollbackCursor};
pub use error::{ErrorContext, ModelError};
pub use expr::{
    BinaryOp, BuiltinFn, Expr, MathConst, ParameterTable, UnaryOp, is_valid_param_name,
};
pub use ids::{BodyId, ConfigId, ContentHash, FeatureId, RevisionId};
#[cfg(not(target_arch = "wasm32"))]
pub use io::{write_atomic, write_atomic_str};
pub use lifecycle::LifecycleState;
pub use patch::{CstPatch, PatchOp};
pub use ptn::{
    CurveKindDto, DisambiguationStageDto, EdgeSignatureDto, EntityAnchor, EntityKindDto,
    ExactRationalDto, FaceSignatureDto, LocalRoleDto, OriginFeatureDto, PersistentRefDto,
    PtnResolution, PtnResolver, SurfaceKindDto, TopoTagDto, VertexSignatureDto,
};
#[cfg(feature = "store")]
pub use store::{
    CheckpointEntry, CheckpointKey, ModelStore, ModelStoreConfig, UndoEntry, UndoStack,
};
pub use units::{Dimension, Quantity, Unit, parse_unit, to_unit};
