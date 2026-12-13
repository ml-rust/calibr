//! Exact dimensional analysis, physical units, and canonical SI quantity arithmetic.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::ModelError;

/// Exact physical dimension exponents in canonical 7-SI + angle basis
/// `(length, angle, mass, time, temperature, current, amount)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Dimension {
    /// Length exponent (`m^length`).
    pub length: i8,
    /// Angle exponent (`rad^angle`).
    pub angle: i8,
    /// Mass exponent (`kg^mass`).
    pub mass: i8,
    /// Time exponent (`s^time`).
    #[serde(default)]
    pub time: i8,
    /// Thermodynamic temperature exponent (`K^temperature`).
    #[serde(default)]
    pub temperature: i8,
    /// Electric current exponent (`A^current`).
    #[serde(default)]
    pub current: i8,
    /// Amount of substance exponent (`mol^amount`).
    #[serde(default)]
    pub amount: i8,
}

impl Dimension {
    /// Dimensionless scalar (`L^0 A^0 M^0 T^0 Theta^0 I^0 N^0`).
    pub const DIMENSIONLESS: Self = Self {
        length: 0,
        angle: 0,
        mass: 0,
        time: 0,
        temperature: 0,
        current: 0,
        amount: 0,
    };

    /// Pure length (`m^1`).
    pub const LENGTH: Self = Self {
        length: 1,
        angle: 0,
        mass: 0,
        time: 0,
        temperature: 0,
        current: 0,
        amount: 0,
    };

    /// Pure plane angle (`rad^1`).
    pub const ANGLE: Self = Self {
        length: 0,
        angle: 1,
        mass: 0,
        time: 0,
        temperature: 0,
        current: 0,
        amount: 0,
    };

    /// Pure mass (`kg^1`).
    pub const MASS: Self = Self {
        length: 0,
        angle: 0,
        mass: 1,
        time: 0,
        temperature: 0,
        current: 0,
        amount: 0,
    };

    /// Pure time (`s^1`).
    pub const TIME: Self = Self {
        length: 0,
        angle: 0,
        mass: 0,
        time: 1,
        temperature: 0,
        current: 0,
        amount: 0,
    };

    /// Pure thermodynamic temperature (`K^1`).
    pub const TEMPERATURE: Self = Self {
        length: 0,
        angle: 0,
        mass: 0,
        time: 0,
        temperature: 1,
        current: 0,
        amount: 0,
    };

    /// Pure electric current (`A^1`).
    pub const CURRENT: Self = Self {
        length: 0,
        angle: 0,
        mass: 0,
        time: 0,
        temperature: 0,
        current: 1,
        amount: 0,
    };

    /// Pure amount of substance (`mol^1`).
    pub const AMOUNT: Self = Self {
        length: 0,
        angle: 0,
        mass: 0,
        time: 0,
        temperature: 0,
        current: 0,
        amount: 1,
    };

    /// Mechanical force (`kg * m * s^-2`).
    pub const FORCE: Self = Self {
        length: 1,
        angle: 0,
        mass: 1,
        time: -2,
        temperature: 0,
        current: 0,
        amount: 0,
    };

    /// Mechanical pressure or stress (`kg * m^-1 * s^-2`).
    pub const PRESSURE: Self = Self {
        length: -1,
        angle: 0,
        mass: 1,
        time: -2,
        temperature: 0,
        current: 0,
        amount: 0,
    };

    /// Multiplies two dimensions by adding their exponents with overflow checking.
    pub fn checked_mul(self, other: Self) -> Result<Self, ModelError> {
        let length = self
            .length
            .checked_add(other.length)
            .ok_or(ModelError::NonFiniteValue)?;
        let angle = self
            .angle
            .checked_add(other.angle)
            .ok_or(ModelError::NonFiniteValue)?;
        let mass = self
            .mass
            .checked_add(other.mass)
            .ok_or(ModelError::NonFiniteValue)?;
        let time = self
            .time
            .checked_add(other.time)
            .ok_or(ModelError::NonFiniteValue)?;
        let temperature = self
            .temperature
            .checked_add(other.temperature)
            .ok_or(ModelError::NonFiniteValue)?;
        let current = self
            .current
            .checked_add(other.current)
            .ok_or(ModelError::NonFiniteValue)?;
        let amount = self
            .amount
            .checked_add(other.amount)
            .ok_or(ModelError::NonFiniteValue)?;
        Ok(Self {
            length,
            angle,
            mass,
            time,
            temperature,
            current,
            amount,
        })
    }

    /// Divides two dimensions by subtracting their exponents with overflow checking.
    pub fn checked_div(self, other: Self) -> Result<Self, ModelError> {
        let length = self
            .length
            .checked_sub(other.length)
            .ok_or(ModelError::NonFiniteValue)?;
        let angle = self
            .angle
            .checked_sub(other.angle)
            .ok_or(ModelError::NonFiniteValue)?;
        let mass = self
            .mass
            .checked_sub(other.mass)
            .ok_or(ModelError::NonFiniteValue)?;
        let time = self
            .time
            .checked_sub(other.time)
            .ok_or(ModelError::NonFiniteValue)?;
        let temperature = self
            .temperature
            .checked_sub(other.temperature)
            .ok_or(ModelError::NonFiniteValue)?;
        let current = self
            .current
            .checked_sub(other.current)
            .ok_or(ModelError::NonFiniteValue)?;
        let amount = self
            .amount
            .checked_sub(other.amount)
            .ok_or(ModelError::NonFiniteValue)?;
        Ok(Self {
            length,
            angle,
            mass,
            time,
            temperature,
            current,
            amount,
        })
    }

    /// Scales dimension exponents by integer power `exp`.
    pub fn checked_pow(self, exp: i8) -> Result<Self, ModelError> {
        let length = self
            .length
            .checked_mul(exp)
            .ok_or(ModelError::NonFiniteValue)?;
        let angle = self
            .angle
            .checked_mul(exp)
            .ok_or(ModelError::NonFiniteValue)?;
        let mass = self
            .mass
            .checked_mul(exp)
            .ok_or(ModelError::NonFiniteValue)?;
        let time = self
            .time
            .checked_mul(exp)
            .ok_or(ModelError::NonFiniteValue)?;
        let temperature = self
            .temperature
            .checked_mul(exp)
            .ok_or(ModelError::NonFiniteValue)?;
        let current = self
            .current
            .checked_mul(exp)
            .ok_or(ModelError::NonFiniteValue)?;
        let amount = self
            .amount
            .checked_mul(exp)
            .ok_or(ModelError::NonFiniteValue)?;
        Ok(Self {
            length,
            angle,
            mass,
            time,
            temperature,
            current,
            amount,
        })
    }

    /// Takes the square-root dimension when all exponents are even.
    pub fn checked_sqrt(self) -> Result<Self, ModelError> {
        if self.length % 2 != 0
            || self.angle % 2 != 0
            || self.mass % 2 != 0
            || self.time % 2 != 0
            || self.temperature % 2 != 0
            || self.current % 2 != 0
            || self.amount % 2 != 0
        {
            return Err(ModelError::DimensionMismatch {
                expected: "even dimension exponents for sqrt".to_string(),
                actual: self.to_string(),
            });
        }
        Ok(Self {
            length: self.length / 2,
            angle: self.angle / 2,
            mass: self.mass / 2,
            time: self.time / 2,
            temperature: self.temperature / 2,
            current: self.current / 2,
            amount: self.amount / 2,
        })
    }
}

impl fmt::Display for Dimension {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == Self::DIMENSIONLESS {
            return f.write_str("dimensionless");
        }
        let mut first = true;
        for (sym, exp) in [
            ("m", self.length),
            ("rad", self.angle),
            ("kg", self.mass),
            ("s", self.time),
            ("K", self.temperature),
            ("A", self.current),
            ("mol", self.amount),
        ] {
            if exp == 0 {
                continue;
            }
            if !first {
                f.write_str("*")?;
            }
            first = false;
            if exp == 1 {
                f.write_str(sym)?;
            } else {
                write!(f, "{sym}^{exp}")?;
            }
        }
        Ok(())
    }
}

/// Supported physical units for parametric expressions and document headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Unit {
    /// Dimensionless scalar (`1`).
    Dimensionless,
    /// Millimeters (`0.001 m`).
    Mm,
    /// Centimeters (`0.01 m`).
    Cm,
    /// Meters (`1 m`, canonical SI length).
    M,
    /// International inches (`0.0254 m`).
    In,
    /// International feet (`0.3048 m`).
    Ft,
    /// Radians (`1 rad`, canonical SI angle).
    Rad,
    /// Degrees (`pi / 180 rad`).
    Deg,
    /// Kilograms (`1 kg`, canonical SI mass).
    Kg,
    /// Grams (`0.001 kg`).
    G,
    /// International avoirdupois pounds (`0.45359237 kg`).
    Lb,
    /// Kelvin (`1 K`, canonical SI thermodynamic temperature).
    Kelvin,
    /// Temperature difference in Kelvin (`1 K`).
    DeltaKelvin,
    /// Temperature difference in degrees Celsius (`1 K`).
    DeltaCelsius,
    /// Seconds (`1 s`, canonical SI time).
    Second,
    /// Newtons (`1 kg*m*s^-2`, canonical SI force).
    Newton,
    /// Pascals (`1 kg*m^-1*s^-2`, canonical SI pressure/stress).
    Pascal,
    /// Megapascals (`1e6 Pa`).
    MegaPascal,
    /// Gigapascals (`1e9 Pa`).
    GigaPascal,
}

impl Unit {
    /// Returns `true` when this unit is a pure length unit valid for document headers.
    #[inline]
    pub const fn is_length(self) -> bool {
        matches!(self, Self::Mm | Self::Cm | Self::M | Self::In | Self::Ft)
    }

    /// Physical dimension associated with this unit.
    #[inline]
    pub const fn dimension(self) -> Dimension {
        match self {
            Self::Dimensionless => Dimension::DIMENSIONLESS,
            Self::Mm | Self::Cm | Self::M | Self::In | Self::Ft => Dimension::LENGTH,
            Self::Rad | Self::Deg => Dimension::ANGLE,
            Self::Kg | Self::G | Self::Lb => Dimension::MASS,
            Self::Kelvin | Self::DeltaKelvin | Self::DeltaCelsius => Dimension::TEMPERATURE,
            Self::Second => Dimension::TIME,
            Self::Newton => Dimension::FORCE,
            Self::Pascal | Self::MegaPascal | Self::GigaPascal => Dimension::PRESSURE,
        }
    }

    /// Conversion multiplier from `self` into canonical SI (`m`, `rad`, `kg`, `s`, `K`, `A`, `mol`).
    #[inline]
    pub const fn si_scale(self) -> f64 {
        match self {
            Self::Dimensionless
            | Self::M
            | Self::Rad
            | Self::Kg
            | Self::Kelvin
            | Self::DeltaKelvin
            | Self::DeltaCelsius
            | Self::Second
            | Self::Newton
            | Self::Pascal => 1.0,
            Self::Mm | Self::G => 1e-3,
            Self::Cm => 1e-2,
            Self::In => 0.0254,
            Self::Ft => 0.3048,
            Self::Deg => std::f64::consts::PI / 180.0,
            Self::Lb => 0.453_592_37,
            Self::MegaPascal => 1e6,
            Self::GigaPascal => 1e9,
        }
    }

    /// Canonical unit symbol keyword.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dimensionless => "dimensionless",
            Self::Mm => "mm",
            Self::Cm => "cm",
            Self::M => "m",
            Self::In => "in",
            Self::Ft => "ft",
            Self::Rad => "rad",
            Self::Deg => "deg",
            Self::Kg => "kg",
            Self::G => "g",
            Self::Lb => "lb",
            Self::Kelvin => "K",
            Self::DeltaKelvin => "dK",
            Self::DeltaCelsius => "dC",
            Self::Second => "s",
            Self::Newton => "N",
            Self::Pascal => "Pa",
            Self::MegaPascal => "MPa",
            Self::GigaPascal => "GPa",
        }
    }
}

impl fmt::Display for Unit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Unit {
    type Err = ModelError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        parse_unit(s)
    }
}

/// Parses a physical unit symbol into a [`Unit`].
pub fn parse_unit(input: &str) -> Result<Unit, ModelError> {
    let trimmed = input.trim();
    match trimmed {
        "K" => return Ok(Unit::Kelvin),
        "dK" => return Ok(Unit::DeltaKelvin),
        "dC" => return Ok(Unit::DeltaCelsius),
        "s" => return Ok(Unit::Second),
        "N" => return Ok(Unit::Newton),
        "Pa" => return Ok(Unit::Pascal),
        "MPa" => return Ok(Unit::MegaPascal),
        "GPa" => return Ok(Unit::GigaPascal),
        _ => {}
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "dimensionless" | "unitless" => Ok(Unit::Dimensionless),
        "mm" => Ok(Unit::Mm),
        "cm" => Ok(Unit::Cm),
        "m" => Ok(Unit::M),
        "in" => Ok(Unit::In),
        "ft" => Ok(Unit::Ft),
        "rad" => Ok(Unit::Rad),
        "deg" => Ok(Unit::Deg),
        "kg" => Ok(Unit::Kg),
        "g" => Ok(Unit::G),
        "lb" => Ok(Unit::Lb),
        "k" => Ok(Unit::Kelvin),
        "dk" => Ok(Unit::DeltaKelvin),
        "dc" => Ok(Unit::DeltaCelsius),
        "s" => Ok(Unit::Second),
        "n" => Ok(Unit::Newton),
        "pa" => Ok(Unit::Pascal),
        "mpa" => Ok(Unit::MegaPascal),
        "gpa" => Ok(Unit::GigaPascal),
        _ => Err(ModelError::InvalidUnit(trimmed.to_string())),
    }
}

/// Physical quantity stored in canonical SI units (`m`, `rad`, `kg`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Quantity {
    /// Numeric magnitude in canonical SI units.
    pub value: f64,
    /// Exact dimensional exponents.
    pub dim: Dimension,
}

impl Quantity {
    /// Constructs a finite [`Quantity`] in canonical SI units.
    pub fn new(value: f64, dim: Dimension) -> Result<Self, ModelError> {
        if !value.is_finite() {
            return Err(ModelError::NonFiniteValue);
        }
        Ok(Self {
            value: if value == 0.0 { 0.0 } else { value },
            dim,
        })
    }

    /// Constructs a [`Quantity`] from a numeric magnitude expressed in `unit`.
    pub fn from_unit(value: f64, unit: Unit) -> Result<Self, ModelError> {
        Self::new(value * unit.si_scale(), unit.dimension())
    }

    /// Constructs a dimensionless scalar [`Quantity`].
    pub fn scalar(value: f64) -> Result<Self, ModelError> {
        Self::new(value, Dimension::DIMENSIONLESS)
    }

    /// Converts this quantity into `unit`, checking dimensional compatibility.
    pub fn to_unit(self, unit: Unit) -> Result<f64, ModelError> {
        to_unit(self, unit)
    }

    /// Checked addition requiring identical dimensions.
    pub fn checked_add(self, rhs: Self) -> Result<Self, ModelError> {
        if self.dim != rhs.dim {
            return Err(ModelError::DimensionMismatch {
                expected: self.dim.to_string(),
                actual: rhs.dim.to_string(),
            });
        }
        Self::new(self.value + rhs.value, self.dim)
    }

    /// Checked subtraction requiring identical dimensions.
    pub fn checked_sub(self, rhs: Self) -> Result<Self, ModelError> {
        if self.dim != rhs.dim {
            return Err(ModelError::DimensionMismatch {
                expected: self.dim.to_string(),
                actual: rhs.dim.to_string(),
            });
        }
        Self::new(self.value - rhs.value, self.dim)
    }

    /// Checked multiplication combining dimensions.
    pub fn checked_mul(self, rhs: Self) -> Result<Self, ModelError> {
        let dim = self.dim.checked_mul(rhs.dim)?;
        Self::new(self.value * rhs.value, dim)
    }

    /// Checked division subtracting dimensions and rejecting zero divisors.
    pub fn checked_div(self, rhs: Self) -> Result<Self, ModelError> {
        if rhs.value == 0.0 {
            return Err(ModelError::DivisionByZero);
        }
        let dim = self.dim.checked_div(rhs.dim)?;
        Self::new(self.value / rhs.value, dim)
    }

    /// Checked arithmetic negation preserving dimension.
    pub fn checked_neg(self) -> Result<Self, ModelError> {
        Self::new(-self.value, self.dim)
    }

    /// Checked exponentiation requiring a dimensionless exponent.
    ///
    /// Dimensioned bases accept exact integer exponents (and half-integer exponents when all
    /// dimension exponents are even).
    pub fn checked_pow(self, exp: Self) -> Result<Self, ModelError> {
        if exp.dim != Dimension::DIMENSIONLESS {
            return Err(ModelError::DimensionMismatch {
                expected: Dimension::DIMENSIONLESS.to_string(),
                actual: exp.dim.to_string(),
            });
        }
        if self.dim == Dimension::DIMENSIONLESS {
            if self.value == 0.0 && exp.value < 0.0 {
                return Err(ModelError::DivisionByZero);
            }
            return Self::new(self.value.powf(exp.value), Dimension::DIMENSIONLESS);
        }

        let rounded = exp.value.round();
        let i8_range = f64::from(i8::MIN)..=f64::from(i8::MAX);
        if (exp.value - rounded).abs() <= 1e-12 && i8_range.contains(&rounded) {
            let n = rounded as i8;
            if self.value == 0.0 && n < 0 {
                return Err(ModelError::DivisionByZero);
            }
            let dim = self.dim.checked_pow(n)?;
            return Self::new(self.value.powi(i32::from(n)), dim);
        }

        let twice = 2.0 * exp.value;
        let twice_rounded = twice.round();
        if (twice - twice_rounded).abs() <= 1e-12 && i8_range.contains(&twice_rounded) {
            let half_dim = self.dim.checked_sqrt()?;
            let k = twice_rounded as i8;
            if self.value < 0.0 || (self.value == 0.0 && k < 0) {
                return Err(if self.value == 0.0 && k < 0 {
                    ModelError::DivisionByZero
                } else {
                    ModelError::NonFiniteValue
                });
            }
            let dim = half_dim.checked_pow(k)?;
            return Self::new(self.value.sqrt().powi(i32::from(k)), dim);
        }

        Err(ModelError::DimensionMismatch {
            expected: "integer exponent for dimensioned base".to_string(),
            actual: format!("base {} raised to {}", self.dim, exp.value),
        })
    }

    /// Checked square root halving even dimension exponents.
    pub fn checked_sqrt(self) -> Result<Self, ModelError> {
        if self.value < 0.0 {
            return Err(ModelError::NonFiniteValue);
        }
        let dim = self.dim.checked_sqrt()?;
        Self::new(self.value.sqrt(), dim)
    }

    /// Checked absolute value preserving dimension.
    pub fn checked_abs(self) -> Result<Self, ModelError> {
        Self::new(self.value.abs(), self.dim)
    }

    /// Checked minimum requiring identical dimensions.
    pub fn checked_min(self, rhs: Self) -> Result<Self, ModelError> {
        if self.dim != rhs.dim {
            return Err(ModelError::DimensionMismatch {
                expected: self.dim.to_string(),
                actual: rhs.dim.to_string(),
            });
        }
        Self::new(self.value.min(rhs.value), self.dim)
    }

    /// Checked maximum requiring identical dimensions.
    pub fn checked_max(self, rhs: Self) -> Result<Self, ModelError> {
        if self.dim != rhs.dim {
            return Err(ModelError::DimensionMismatch {
                expected: self.dim.to_string(),
                actual: rhs.dim.to_string(),
            });
        }
        Self::new(self.value.max(rhs.value), self.dim)
    }
}

/// Converts `quantity` into the requested physical `unit`.
pub fn to_unit(quantity: Quantity, unit: Unit) -> Result<f64, ModelError> {
    if quantity.dim != unit.dimension() {
        return Err(ModelError::DimensionMismatch {
            expected: unit.dimension().to_string(),
            actual: quantity.dim.to_string(),
        });
    }
    let out = quantity.value / unit.si_scale();
    if !out.is_finite() {
        return Err(ModelError::NonFiniteValue);
    }
    Ok(if out == 0.0 { 0.0 } else { out })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_conversions_and_dimensional_algebra_match_si() -> Result<(), Box<dyn std::error::Error>>
    {
        let len_in = Quantity::from_unit(1.0, Unit::In)?;
        assert!((to_unit(len_in, Unit::Mm)? - 25.4).abs() < 1e-12);

        let len_ft = Quantity::from_unit(2.0, Unit::Ft)?;
        assert!((to_unit(len_ft, Unit::In)? - 24.0).abs() < 1e-12);

        let ang = Quantity::from_unit(180.0, Unit::Deg)?;
        assert!((to_unit(ang, Unit::Rad)? - std::f64::consts::PI).abs() < 1e-12);

        let mass = Quantity::from_unit(500.0, Unit::G)?;
        assert!((to_unit(mass, Unit::Kg)? - 0.5).abs() < 1e-12);

        let area = len_in.checked_mul(Quantity::from_unit(25.4, Unit::Mm)?)?;
        assert_eq!(area.dim.length, 2);
        let root = area.checked_sqrt()?;
        assert_eq!(root.dim, Dimension::LENGTH);
        assert!((to_unit(root, Unit::Mm)? - 25.4).abs() < 1e-12);

        assert!(matches!(
            len_in.checked_add(ang),
            Err(ModelError::DimensionMismatch { .. })
        ));
        assert!(matches!(
            len_in.checked_div(Quantity::scalar(0.0)?),
            Err(ModelError::DivisionByZero)
        ));
        assert!(matches!(
            to_unit(len_in, Unit::Kg),
            Err(ModelError::DimensionMismatch { .. })
        ));
        assert!(parse_unit("parsec").is_err());
        Ok(())
    }

    #[test]
    fn extended_si_units_and_is_length_guard_work() -> Result<(), Box<dyn std::error::Error>> {
        assert!(Unit::Mm.is_length());
        assert!(Unit::M.is_length());
        assert!(Unit::In.is_length());
        assert!(!Unit::Kelvin.is_length());
        assert!(!Unit::DeltaKelvin.is_length());
        assert!(!Unit::DeltaCelsius.is_length());
        assert!(!Unit::Second.is_length());
        assert!(!Unit::Newton.is_length());
        assert!(!Unit::Pascal.is_length());
        assert!(!Unit::MegaPascal.is_length());
        assert!(!Unit::GigaPascal.is_length());

        assert_eq!(parse_unit("K")?, Unit::Kelvin);
        assert_eq!(parse_unit("dK")?, Unit::DeltaKelvin);
        assert_eq!(parse_unit("dC")?, Unit::DeltaCelsius);
        assert_eq!(parse_unit("s")?, Unit::Second);
        assert_eq!(parse_unit("N")?, Unit::Newton);
        assert_eq!(parse_unit("Pa")?, Unit::Pascal);
        assert_eq!(parse_unit("MPa")?, Unit::MegaPascal);
        assert_eq!(parse_unit("GPa")?, Unit::GigaPascal);

        let stress = Quantity::from_unit(250.0, Unit::MegaPascal)?;
        assert!((to_unit(stress, Unit::Pascal)? - 250_000_000.0).abs() < 1e-6);
        let modulus = Quantity::from_unit(70.0, Unit::GigaPascal)?;
        assert!((to_unit(modulus, Unit::MegaPascal)? - 70_000.0).abs() < 1e-6);

        let area = Quantity::from_unit(10.0, Unit::Mm)?
            .checked_mul(Quantity::from_unit(10.0, Unit::Mm)?)?;
        let force = stress.checked_mul(area)?;
        assert_eq!(force.dim, Dimension::FORCE);
        assert!((to_unit(force, Unit::Newton)? - 25_000.0).abs() < 1e-6);

        let dt = Quantity::from_unit(50.0, Unit::DeltaCelsius)?;
        assert!((to_unit(dt, Unit::DeltaKelvin)? - 50.0).abs() < 1e-12);
        assert!((to_unit(dt, Unit::Kelvin)? - 50.0).abs() < 1e-12);
        Ok(())
    }
}
