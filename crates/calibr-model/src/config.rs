//! Configurations, family tables, and resolved parametric model states.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::cst::{ConfigDecl, CstDocument};
use crate::dag::{EvaluationPlan, FeatureDag};
use crate::error::ModelError;
use crate::expr::ParameterTable;
use crate::ids::{ConfigId, FeatureId};

/// Named part configuration / family-table entry overriding parameters, suppression, and metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Configuration {
    /// Stable configuration identifier.
    pub id: ConfigId,
    /// User-visible configuration name.
    pub name: String,
    /// Parameter expression overrides keyed by parameter name.
    pub param_overrides: BTreeMap<String, String>,
    /// Feature suppression overrides keyed by [`FeatureId`].
    pub suppress_overrides: BTreeMap<FeatureId, bool>,
    /// Optional material designation override.
    pub material: Option<String>,
    /// Optional manufacturing part number override.
    pub part_number: Option<String>,
    /// Whether this configuration is excluded from BOM generation.
    pub bom_excluded: bool,
    /// Optional minimum fillet radius threshold (mm) for FEA defeatured variants.
    pub fea_defeature_min_radius_mm: Option<f64>,
}

impl Configuration {
    /// Creates an empty [`Configuration`] with default metadata.
    pub fn new(id: ConfigId, name: impl Into<String>) -> Self {
        Self {
            id,
            name: name.into(),
            param_overrides: BTreeMap::new(),
            suppress_overrides: BTreeMap::new(),
            material: None,
            part_number: None,
            bom_excluded: false,
            fea_defeature_min_radius_mm: None,
        }
    }
}

impl From<&ConfigDecl> for Configuration {
    fn from(decl: &ConfigDecl) -> Self {
        Self {
            id: decl.id,
            name: decl.name.clone(),
            param_overrides: decl.param_overrides.clone(),
            suppress_overrides: decl.suppress_overrides.clone(),
            material: decl.material.clone(),
            part_number: decl.part_number.clone(),
            bom_excluded: decl.bom_excluded,
            fea_defeature_min_radius_mm: decl.fea_defeature_min_radius_mm,
        }
    }
}

impl From<Configuration> for ConfigDecl {
    fn from(cfg: Configuration) -> Self {
        let mut decl = Self::new(cfg.id, cfg.name);
        decl.param_overrides = cfg.param_overrides;
        decl.suppress_overrides = cfg.suppress_overrides;
        decl.material = cfg.material;
        decl.part_number = cfg.part_number;
        decl.bom_excluded = cfg.bom_excluded;
        decl.fea_defeature_min_radius_mm = cfg.fea_defeature_min_radius_mm;
        decl.rebuild_from_fields();
        decl
    }
}

/// Collection of [`Configuration`] variants indexed deterministically by [`ConfigId`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct FamilyTable {
    /// Configurations keyed by [`ConfigId`].
    pub configs: BTreeMap<ConfigId, Configuration>,
}

impl FamilyTable {
    /// Builds a [`FamilyTable`] from all `config` declarations in `doc`.
    pub fn from_document(doc: &CstDocument) -> Result<Self, ModelError> {
        let mut configs = BTreeMap::new();
        for decl in doc.configs() {
            if configs.insert(decl.id, Configuration::from(decl)).is_some() {
                return Err(ModelError::PatchError(format!(
                    "duplicate configuration id {}",
                    decl.id
                )));
            }
        }
        Ok(Self { configs })
    }

    /// Inserts or replaces a [`Configuration`] entry.
    pub fn insert(&mut self, config: Configuration) {
        self.configs.insert(config.id, config);
    }

    /// Returns a reference to the [`Configuration`] matching `id`.
    pub fn get(&self, id: ConfigId) -> Result<&Configuration, ModelError> {
        self.configs.get(&id).ok_or(ModelError::UnknownConfig(id))
    }

    /// Resolves parameters, feature DAG, and evaluation plan for `doc` under `config_id`
    /// (falling back to `doc.header().active_config` when `config_id` is `None`).
    pub fn resolve(
        &self,
        doc: &CstDocument,
        config_id: Option<ConfigId>,
    ) -> Result<ResolvedModelState, ModelError> {
        let target_id = config_id.or_else(|| doc.header().active_config);
        let active = match target_id {
            Some(cid) => Some(self.get(cid)?.clone()),
            None => None,
        };

        let mut raw_params = BTreeMap::new();
        for decl in doc.params() {
            raw_params.insert(decl.name.clone(), decl.expr.clone());
        }

        if let Some(cfg) = &active {
            for (name, expr) in &cfg.param_overrides {
                if !raw_params.contains_key(name) {
                    return Err(ModelError::UnknownParameter(name.clone()));
                }
                raw_params.insert(name.clone(), expr.clone());
            }
        }

        let parameters = ParameterTable::from_exprs_with_unit(&raw_params, doc.header().units)?;
        let dag = FeatureDag::from_document_with_config(doc, active.as_ref())?;
        let plan = dag.evaluation_plan()?;

        Ok(ResolvedModelState {
            active_config: active.as_ref().map(|c| c.id),
            material: active.as_ref().and_then(|c| c.material.clone()),
            part_number: active.as_ref().and_then(|c| c.part_number.clone()),
            bom_excluded: active.as_ref().is_some_and(|c| c.bom_excluded),
            fea_defeature_min_radius_mm: active
                .as_ref()
                .and_then(|c| c.fea_defeature_min_radius_mm),
            config: active,
            parameters,
            dag,
            plan,
        })
    }
}

/// Fully resolved parametric state of a [`CstDocument`] for a specific configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedModelState {
    /// Active configuration identifier, if any.
    pub active_config: Option<ConfigId>,
    /// Active configuration metadata, if any.
    pub config: Option<Configuration>,
    /// Topologically resolved parameters in canonical SI units.
    pub parameters: ParameterTable,
    /// Configuration-adjusted multi-body feature DAG.
    pub dag: FeatureDag,
    /// Deterministic evaluation plan honoring rollback and suppression.
    pub plan: EvaluationPlan,
    /// Resolved material name, if specified.
    pub material: Option<String>,
    /// Resolved part number, if specified.
    pub part_number: Option<String>,
    /// Whether this configuration is excluded from BOM output.
    pub bom_excluded: bool,
    /// Minimum fillet radius threshold (mm) for FEA defeaturing, if any.
    pub fea_defeature_min_radius_mm: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::units::{Unit, to_unit};

    #[test]
    fn family_table_resolves_overrides_and_metadata() -> Result<(), Box<dyn std::error::Error>> {
        let src = concat!(
            "calibr 1\n",
            "units mm\n",
            "lifecycle in_work\n",
            "active_config 1\n",
            "param width = 40 mm\n",
            "param depth = width / 2\n",
            "body 1 \"Bracket\"\n",
            "feature 1 sketch \"Profile\" body=1\n",
            "feature 2 extrude \"Block\" body=1 deps=1\n",
            "feature 3 fillet \"Cosmetic Blend\" body=1 deps=2\n",
            "config 1 \"Production\" {\n",
            "    material = \"6061-T6\"\n",
            "    part_number = \"BRK-100\"\n",
            "}\n",
            "config 2 \"FEA Defeatured\" {\n",
            "    param width = 60 mm\n",
            "    suppress 3 = true\n",
            "    bom_excluded = true\n",
            "    fea_defeature_min_radius_mm = 2.0\n",
            "}\n",
        );
        let doc = CstDocument::parse(src)?;
        let table = FamilyTable::from_document(&doc)?;

        let prod = table.resolve(&doc, None)?;
        assert_eq!(prod.active_config, Some(ConfigId(1)));
        assert_eq!(prod.material.as_deref(), Some("6061-T6"));
        assert!(!prod.bom_excluded);
        assert_eq!(
            prod.plan.active_order,
            vec![FeatureId(1), FeatureId(2), FeatureId(3)]
        );
        let prod_depth = prod.parameters.get("depth").ok_or("missing depth")?;
        assert!((to_unit(prod_depth, Unit::Mm)? - 20.0).abs() < 1e-12);

        let fea = table.resolve(&doc, Some(ConfigId(2)))?;
        assert_eq!(fea.active_config, Some(ConfigId(2)));
        assert!(fea.bom_excluded);
        assert_eq!(fea.fea_defeature_min_radius_mm, Some(2.0));
        assert_eq!(fea.plan.active_order, vec![FeatureId(1), FeatureId(2)]);
        assert!(fea.plan.suppressed.contains(&FeatureId(3)));
        let fea_depth = fea.parameters.get("depth").ok_or("missing depth")?;
        assert!((to_unit(fea_depth, Unit::Mm)? - 30.0).abs() < 1e-12);

        assert!(matches!(
            table.resolve(&doc, Some(ConfigId(99))),
            Err(ModelError::UnknownConfig(ConfigId(99)))
        ));
        Ok(())
    }
}
