//! Deterministic Git-diffable engineering and manufacturing bills of materials (`eBOM` / `mBOM`).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use calibr_model::ContentHash;
use serde::{Deserialize, Serialize};

use crate::error::AssemblyError;
use crate::ids::{ComponentId, InstanceId};
use crate::math::canon_f64;
use crate::scene::AssemblyScene;

/// Bill-of-materials organizational view (`Engineering` vs `Manufacturing`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum BomKind {
    /// Engineering BOM rolled up in canonical part-number order.
    Engineering,
    /// Manufacturing BOM separated into Make (`is_buy_cots = false`) and Buy/COTS (`is_buy_cots = true`) sections.
    Manufacturing,
}

impl BomKind {
    const fn label(self) -> &'static str {
        match self {
            Self::Engineering => "engineering",
            Self::Manufacturing => "manufacturing",
        }
    }
}

/// Aggregated BOM line item grouped deterministically by part number.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BomLine {
    /// One-based sequential line item number inside the owning [`BomTable`].
    pub item_no: u32,
    /// Engineering part number key.
    pub part_number: String,
    /// Component name.
    pub name: String,
    /// Engineering revision tag.
    pub revision: String,
    /// Material specification string.
    pub material: String,
    /// Total active quantity across all assembly occurrences.
    pub qty: u32,
    /// Effective mass per instance in kilograms.
    pub unit_mass_kg: f64,
    /// Line total mass `qty * unit_mass_kg` in kilograms.
    pub total_mass_kg: f64,
    /// `true` when purchased COTS hardware; `false` for manufactured parts.
    pub is_buy_cots: bool,
    /// Optional vendor catalog SKU.
    pub vendor_sku: Option<String>,
    /// Sorted list of active instance identifiers summed into this line.
    pub instance_ids: Vec<InstanceId>,
}

/// Deterministic content-addressed bill of materials with Git-diffable canonical text output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BomTable {
    /// BOM classification (`Engineering` or `Manufacturing`).
    pub kind: BomKind,
    /// Sorted and sequentially numbered line items.
    pub lines: Vec<BomLine>,
    /// Total assembly mass summed across all lines in kilograms.
    pub total_mass_kg: f64,
    /// BLAKE3 digest of [`Self::to_canonical_text`].
    pub digest: ContentHash,
}

impl BomTable {
    /// Serializes this BOM into deterministic, line-oriented ASCII text suitable for Git diffs.
    #[must_use]
    pub fn to_canonical_text(&self) -> String {
        let mut out = String::with_capacity(128 + self.lines.len() * 160);
        let _ = writeln!(
            out,
            "BOM|kind={}|total_mass_kg={:.9}|lines={}",
            self.kind.label(),
            canon_f64(self.total_mass_kg),
            self.lines.len()
        );
        for line in &self.lines {
            let origin = if line.is_buy_cots { "BUY" } else { "MAKE" };
            let sku = line.vendor_sku.as_deref().unwrap_or("-");
            let mut ids_str = String::new();
            for (idx, id) in line.instance_ids.iter().enumerate() {
                if idx > 0 {
                    ids_str.push(',');
                }
                let _ = write!(ids_str, "{}", id.0);
            }
            let _ = writeln!(
                out,
                "ITEM|{}|PN={}|REV={}|NAME={}|MAT={}|QTY={}|UNIT_KG={:.9}|TOTAL_KG={:.9}|ORIGIN={}|SKU={}|INSTANCES={}",
                line.item_no,
                sanitize_bom_field(&line.part_number),
                sanitize_bom_field(&line.revision),
                sanitize_bom_field(&line.name),
                sanitize_bom_field(&line.material),
                line.qty,
                canon_f64(line.unit_mass_kg),
                canon_f64(line.total_mass_kg),
                origin,
                sanitize_bom_field(sku),
                ids_str,
            );
        }
        out
    }
}

fn sanitize_bom_field(s: &str) -> String {
    s.replace(['|', '\n', '\r'], "_")
}

/// Deterministic difference report comparing two [`BomTable`] revisions by `part_number`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BomDiff {
    /// Sorted list of part numbers newly added in `new`.
    pub added: Vec<String>,
    /// Sorted list of part numbers removed from `old`.
    pub removed: Vec<String>,
    /// Quantity changes `(part_number, old_qty, new_qty)` sorted by part number.
    pub qty_changed: Vec<(String, u32, u32)>,
    /// Revision changes `(part_number, old_rev, new_rev)` sorted by part number.
    pub rev_changed: Vec<(String, String, String)>,
}

/// Generates a deterministic Engineering BOM (`eBOM`) rolled up across all active, non-excluded instances.
pub fn generate_ebom(scene: &AssemblyScene) -> Result<BomTable, AssemblyError> {
    build_bom(scene, BomKind::Engineering)
}

/// Generates a deterministic Manufacturing BOM (`mBOM`) partitioned cleanly by Make vs Buy/COTS sourcing.
pub fn generate_mbom(scene: &AssemblyScene) -> Result<BomTable, AssemblyError> {
    build_bom(scene, BomKind::Manufacturing)
}

/// Computes added, removed, quantity-changed, and revision-changed lines between `old` and `new`.
#[must_use]
pub fn diff_boms(old: &BomTable, new: &BomTable) -> BomDiff {
    let old_map: BTreeMap<&str, &BomLine> = old
        .lines
        .iter()
        .map(|l| (l.part_number.as_str(), l))
        .collect();
    let new_map: BTreeMap<&str, &BomLine> = new
        .lines
        .iter()
        .map(|l| (l.part_number.as_str(), l))
        .collect();

    let mut all_pns = BTreeMap::<&str, ()>::new();
    for &pn in old_map.keys() {
        all_pns.insert(pn, ());
    }
    for &pn in new_map.keys() {
        all_pns.insert(pn, ());
    }

    let mut added = Vec::new();
    let mut removed = Vec::new();
    let mut qty_changed = Vec::new();
    let mut rev_changed = Vec::new();

    for &pn in all_pns.keys() {
        match (old_map.get(pn), new_map.get(pn)) {
            (None, Some(_)) => added.push(pn.to_string()),
            (Some(_), None) => removed.push(pn.to_string()),
            (Some(&o), Some(&n)) => {
                if o.qty != n.qty {
                    qty_changed.push((pn.to_string(), o.qty, n.qty));
                }
                if o.revision != n.revision {
                    rev_changed.push((pn.to_string(), o.revision.clone(), n.revision.clone()));
                }
            }
            (None, None) => {}
        }
    }

    BomDiff {
        added,
        removed,
        qty_changed,
        rev_changed,
    }
}

struct BomAccum<'a> {
    part_number: String,
    name: &'a str,
    revision: &'a str,
    material: &'a str,
    unit_mass_kg: f64,
    is_buy_cots: bool,
    vendor_sku: Option<&'a str>,
    instance_ids: Vec<InstanceId>,
}

fn build_bom(scene: &AssemblyScene, kind: BomKind) -> Result<BomTable, AssemblyError> {
    let worlds = scene.world_transforms()?;

    let mut unit_mass_cache: BTreeMap<ComponentId, f64> = BTreeMap::new();
    let mut groups: BTreeMap<String, BomAccum<'_>> = BTreeMap::new();

    for &id in worlds.keys() {
        let inst = scene
            .instances
            .get(&id)
            .ok_or(AssemblyError::UnknownInstance(id.0))?;
        let comp = scene
            .components
            .get(&inst.component)
            .ok_or(AssemblyError::UnknownComponent(inst.component.0))?;
        if comp.meta.bom_excluded {
            continue;
        }
        let pn = comp.meta.part_number.trim();
        if pn.is_empty() {
            return Err(AssemblyError::BomError(format!(
                "component {} has empty part_number",
                comp.id.0
            )));
        }

        let unit_mass_kg = if let Some(&m) = unit_mass_cache.get(&comp.id) {
            m
        } else {
            let m = if comp.solid.is_some() || comp.cots_mass_override.is_some() {
                comp.local_mass_properties()?.mass
            } else {
                0.0
            };
            unit_mass_cache.insert(comp.id, m);
            m
        };

        if let Some(existing) = groups.get_mut(pn) {
            if existing.revision != comp.meta.revision
                || existing.name != comp.meta.name
                || existing.material != comp.meta.material
                || existing.is_buy_cots != comp.meta.is_buy_cots
                || existing.vendor_sku != comp.meta.vendor_sku.as_deref()
                || (existing.unit_mass_kg - unit_mass_kg).abs() > 1e-9
            {
                return Err(AssemblyError::BomError(format!(
                    "conflicting metadata or unit mass for part_number '{pn}'"
                )));
            }
            existing.instance_ids.push(id);
        } else {
            groups.insert(
                pn.to_string(),
                BomAccum {
                    part_number: pn.to_string(),
                    name: &comp.meta.name,
                    revision: &comp.meta.revision,
                    material: &comp.meta.material,
                    unit_mass_kg,
                    is_buy_cots: comp.meta.is_buy_cots,
                    vendor_sku: comp.meta.vendor_sku.as_deref(),
                    instance_ids: vec![id],
                },
            );
        }
    }

    let mut entries: Vec<BomAccum<'_>> = groups.into_values().collect();
    match kind {
        BomKind::Engineering => {
            entries.sort_by(|a, b| a.part_number.cmp(&b.part_number));
        }
        BomKind::Manufacturing => {
            entries.sort_by(|a, b| {
                a.is_buy_cots
                    .cmp(&b.is_buy_cots)
                    .then_with(|| a.vendor_sku.cmp(&b.vendor_sku))
                    .then_with(|| a.part_number.cmp(&b.part_number))
            });
        }
    }

    let mut lines = Vec::with_capacity(entries.len());
    let mut total_mass_kg = 0.0_f64;

    for (idx, mut acc) in entries.into_iter().enumerate() {
        acc.instance_ids.sort();
        let item_no = u32::try_from(idx + 1)
            .map_err(|_| AssemblyError::BomError("BOM line count overflows u32".to_string()))?;
        let qty = u32::try_from(acc.instance_ids.len())
            .map_err(|_| AssemblyError::BomError("BOM line quantity overflows u32".to_string()))?;
        let line_mass = (qty as f64) * acc.unit_mass_kg;
        total_mass_kg += line_mass;
        lines.push(BomLine {
            item_no,
            part_number: acc.part_number,
            name: acc.name.to_string(),
            revision: acc.revision.to_string(),
            material: acc.material.to_string(),
            qty,
            unit_mass_kg: acc.unit_mass_kg,
            total_mass_kg: line_mass,
            is_buy_cots: acc.is_buy_cots,
            vendor_sku: acc.vendor_sku.map(str::to_string),
            instance_ids: acc.instance_ids,
        });
    }

    let mut table = BomTable {
        kind,
        lines,
        total_mass_kg,
        digest: ContentHash::ZERO,
    };
    let canonical = table.to_canonical_text();
    table.digest = ContentHash::of_bytes(canonical.as_bytes());
    Ok(table)
}
