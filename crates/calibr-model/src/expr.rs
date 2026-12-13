//! Unit-aware recursive-descent expression parser, canonical formatter, and parameter table.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::error::ModelError;
use crate::units::{Dimension, Quantity, Unit, parse_unit};

/// Unary expression operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum UnaryOp {
    /// Arithmetic negation (`-x`).
    Neg,
    /// Unary identity (`+x`).
    Pos,
}

/// Binary expression operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BinaryOp {
    /// Addition (`+`).
    Add,
    /// Subtraction (`-`).
    Sub,
    /// Multiplication (`*`).
    Mul,
    /// Division (`/`).
    Div,
    /// Exponentiation (`^`).
    Pow,
}

impl BinaryOp {
    const fn symbol(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Pow => "^",
        }
    }

    const fn precedence(self) -> u8 {
        match self {
            Self::Add | Self::Sub => 1,
            Self::Mul | Self::Div => 2,
            Self::Pow => 4,
        }
    }
}

/// Built-in mathematical constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MathConst {
    /// Archimedes' constant `pi`.
    Pi,
    /// Circle constant `tau = 2 * pi`.
    Tau,
}

impl MathConst {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Pi => "pi",
            Self::Tau => "tau",
        }
    }

    const fn value(self) -> f64 {
        match self {
            Self::Pi => std::f64::consts::PI,
            Self::Tau => std::f64::consts::TAU,
        }
    }
}

/// Supported built-in scalar and trigonometric functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BuiltinFn {
    /// Sine (`rad` or dimensionless -> dimensionless).
    Sin,
    /// Cosine (`rad` or dimensionless -> dimensionless).
    Cos,
    /// Tangent (`rad` or dimensionless -> dimensionless).
    Tan,
    /// Arcsine (dimensionless -> `rad`).
    Asin,
    /// Arccosine (dimensionless -> `rad`).
    Acos,
    /// Arctangent (dimensionless -> `rad`).
    Atan,
    /// Two-argument arctangent `atan2(y, x)` (equal dimensions -> `rad`).
    Atan2,
    /// Square root (halves even dimension exponents).
    Sqrt,
    /// Absolute value (preserves dimension).
    Abs,
    /// Minimum of two or more compatible quantities.
    Min,
    /// Maximum of two or more compatible quantities.
    Max,
    /// Floor of a dimensionless scalar.
    Floor,
    /// Ceiling of a dimensionless scalar.
    Ceil,
    /// Nearest integer rounding of a dimensionless scalar.
    Round,
}

impl BuiltinFn {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tan => "tan",
            Self::Asin => "asin",
            Self::Acos => "acos",
            Self::Atan => "atan",
            Self::Atan2 => "atan2",
            Self::Sqrt => "sqrt",
            Self::Abs => "abs",
            Self::Min => "min",
            Self::Max => "max",
            Self::Floor => "floor",
            Self::Ceil => "ceil",
            Self::Round => "round",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        match name {
            "sin" => Some(Self::Sin),
            "cos" => Some(Self::Cos),
            "tan" => Some(Self::Tan),
            "asin" => Some(Self::Asin),
            "acos" => Some(Self::Acos),
            "atan" => Some(Self::Atan),
            "atan2" => Some(Self::Atan2),
            "sqrt" => Some(Self::Sqrt),
            "abs" => Some(Self::Abs),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            "floor" => Some(Self::Floor),
            "ceil" => Some(Self::Ceil),
            "round" => Some(Self::Round),
            _ => None,
        }
    }
}

/// Unit-aware parametric expression abstract syntax tree.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// Dimensionless floating-point scalar literal.
    Number(f64),
    /// Numeric literal paired with a physical unit (`10 mm`, `45 deg`, `2.5 kg`).
    QuantityLiteral {
        /// Numeric value in the given `unit`.
        value: f64,
        /// Physical unit attached to the literal.
        unit: Unit,
    },
    /// Built-in mathematical constant (`pi`, `tau`).
    Constant(MathConst),
    /// Reference to a named model parameter.
    Param(String),
    /// Unary prefix operation.
    Unary {
        /// Unary operator.
        op: UnaryOp,
        /// Operand expression.
        expr: Box<Expr>,
    },
    /// Binary infix operation.
    Binary {
        /// Binary operator.
        op: BinaryOp,
        /// Left-hand operand.
        lhs: Box<Expr>,
        /// Right-hand operand.
        rhs: Box<Expr>,
    },
    /// Built-in function invocation.
    Call {
        /// Built-in function kind.
        func: BuiltinFn,
        /// Argument expressions.
        args: Vec<Expr>,
    },
}

impl Expr {
    /// Parses a parametric expression string into an [`Expr`] AST.
    pub fn parse(input: &str) -> Result<Self, ModelError> {
        let mut parser = Parser::new(input);
        let expr = parser.parse_expr()?;
        parser.skip_ws();
        if !parser.is_eof() {
            return Err(parser.syntax_error(format!(
                "unexpected trailing token at `{}`",
                parser.remaining()
            )));
        }
        Ok(expr)
    }

    /// Collects all parameter names referenced by this expression in deterministic sorted order.
    pub fn referenced_params(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        self.collect_params(&mut out);
        out
    }

    fn collect_params(&self, out: &mut BTreeSet<String>) {
        match self {
            Self::Number(_) | Self::QuantityLiteral { .. } | Self::Constant(_) => {}
            Self::Param(name) => {
                out.insert(name.clone());
            }
            Self::Unary { expr, .. } => expr.collect_params(out),
            Self::Binary { lhs, rhs, .. } => {
                lhs.collect_params(out);
                rhs.collect_params(out);
            }
            Self::Call { args, .. } => {
                for arg in args {
                    arg.collect_params(out);
                }
            }
        }
    }

    /// Evaluates this expression against resolved parameter quantities in canonical SI units.
    pub fn eval(&self, env: &BTreeMap<String, Quantity>) -> Result<Quantity, ModelError> {
        self.eval_inner(env, self)
    }

    fn eval_inner(
        &self,
        env: &BTreeMap<String, Quantity>,
        root: &Self,
    ) -> Result<Quantity, ModelError> {
        match self {
            Self::Number(v) => Quantity::scalar(*v),
            Self::QuantityLiteral { value, unit } => Quantity::from_unit(*value, *unit),
            Self::Constant(c) => Quantity::scalar(c.value()),
            Self::Param(name) => env
                .get(name)
                .copied()
                .ok_or_else(|| ModelError::UnknownParameter(name.clone())),
            Self::Unary { op, expr } => {
                let inner = expr.eval_inner(env, root)?;
                match op {
                    UnaryOp::Neg => inner.checked_neg(),
                    UnaryOp::Pos => Ok(inner),
                }
            }
            Self::Binary { op, lhs, rhs } => {
                let l = lhs.eval_inner(env, root)?;
                let r = rhs.eval_inner(env, root)?;
                match op {
                    BinaryOp::Add => l.checked_add(r),
                    BinaryOp::Sub => l.checked_sub(r),
                    BinaryOp::Mul => l.checked_mul(r),
                    BinaryOp::Div => l.checked_div(r),
                    BinaryOp::Pow => l.checked_pow(r),
                }
            }
            Self::Call { func, args } => eval_builtin(*func, args, env, root),
        }
    }

    fn precedence(&self) -> u8 {
        match self {
            Self::Number(_)
            | Self::QuantityLiteral { .. }
            | Self::Constant(_)
            | Self::Param(_)
            | Self::Call { .. } => 6,
            Self::Unary { .. } => 3,
            Self::Binary { op, .. } => op.precedence(),
        }
    }

    fn fmt_with_prec(&self, f: &mut fmt::Formatter<'_>, min_prec: u8) -> fmt::Result {
        let prec = self.precedence();
        let needs_parens = prec < min_prec;
        if needs_parens {
            f.write_str("(")?;
        }
        match self {
            Self::Number(v) => format_clean_f64(f, *v)?,
            Self::QuantityLiteral { value, unit } => {
                format_clean_f64(f, *value)?;
                write!(f, " {unit}")?;
            }
            Self::Constant(c) => f.write_str(c.as_str())?,
            Self::Param(name) => f.write_str(name)?,
            Self::Unary { op, expr } => {
                let sign = match op {
                    UnaryOp::Neg => "-",
                    UnaryOp::Pos => "+",
                };
                f.write_str(sign)?;
                let child_prec = match expr.as_ref() {
                    Self::Unary { .. } => 5,
                    _ => 3,
                };
                expr.fmt_with_prec(f, child_prec)?;
            }
            Self::Binary { op, lhs, rhs } => {
                let lhs_min = match op {
                    BinaryOp::Pow => 5,
                    _ => op.precedence(),
                };
                let rhs_min = match op {
                    BinaryOp::Add | BinaryOp::Mul => op.precedence(),
                    BinaryOp::Sub | BinaryOp::Div => op.precedence() + 1,
                    BinaryOp::Pow => 3,
                };
                lhs.fmt_with_prec(f, lhs_min)?;
                write!(f, " {} ", op.symbol())?;
                rhs.fmt_with_prec(f, rhs_min)?;
            }
            Self::Call { func, args } => {
                f.write_str(func.as_str())?;
                f.write_str("(")?;
                for (idx, arg) in args.iter().enumerate() {
                    if idx > 0 {
                        f.write_str(", ")?;
                    }
                    arg.fmt_with_prec(f, 0)?;
                }
                f.write_str(")")?;
            }
        }
        if needs_parens {
            f.write_str(")")?;
        }
        Ok(())
    }
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_with_prec(f, 0)
    }
}

fn format_clean_f64(f: &mut fmt::Formatter<'_>, v: f64) -> fmt::Result {
    let clean = if v == 0.0 { 0.0 } else { v };
    write!(f, "{clean}")
}

fn expect_one_arg(vals: &[Quantity], func: BuiltinFn, root: &Expr) -> Result<Quantity, ModelError> {
    let [x] = vals else {
        return Err(ModelError::ExprEval {
            expr: root.to_string(),
            message: format!("{} expects 1 argument", func.as_str()),
        });
    };
    Ok(*x)
}

fn require_dimensionless(qty: Quantity) -> Result<(), ModelError> {
    if qty.dim != Dimension::DIMENSIONLESS {
        return Err(ModelError::DimensionMismatch {
            expected: Dimension::DIMENSIONLESS.to_string(),
            actual: qty.dim.to_string(),
        });
    }
    Ok(())
}

fn eval_builtin(
    func: BuiltinFn,
    args: &[Expr],
    env: &BTreeMap<String, Quantity>,
    root: &Expr,
) -> Result<Quantity, ModelError> {
    let mut vals = Vec::with_capacity(args.len());
    for arg in args {
        vals.push(arg.eval_inner(env, root)?);
    }

    match func {
        BuiltinFn::Sin | BuiltinFn::Cos | BuiltinFn::Tan => {
            let x = expect_one_arg(&vals, func, root)?;
            if x.dim != Dimension::ANGLE && x.dim != Dimension::DIMENSIONLESS {
                return Err(ModelError::DimensionMismatch {
                    expected: "angle or dimensionless".to_string(),
                    actual: x.dim.to_string(),
                });
            }
            let out = match func {
                BuiltinFn::Sin => x.value.sin(),
                BuiltinFn::Cos => x.value.cos(),
                BuiltinFn::Tan => x.value.tan(),
                _ => return Err(ModelError::NonFiniteValue),
            };
            Quantity::scalar(out)
        }
        BuiltinFn::Asin | BuiltinFn::Acos | BuiltinFn::Atan => {
            let x = expect_one_arg(&vals, func, root)?;
            require_dimensionless(x)?;
            if matches!(func, BuiltinFn::Asin | BuiltinFn::Acos) && !(-1.0..=1.0).contains(&x.value)
            {
                return Err(ModelError::ExprEval {
                    expr: root.to_string(),
                    message: format!("{} input {} outside [-1, 1]", func.as_str(), x.value),
                });
            }
            let out = match func {
                BuiltinFn::Asin => x.value.asin(),
                BuiltinFn::Acos => x.value.acos(),
                BuiltinFn::Atan => x.value.atan(),
                _ => return Err(ModelError::NonFiniteValue),
            };
            Quantity::new(out, Dimension::ANGLE)
        }
        BuiltinFn::Atan2 => {
            let [y, x] = vals.as_slice() else {
                return Err(ModelError::ExprEval {
                    expr: root.to_string(),
                    message: "atan2 expects 2 arguments".to_string(),
                });
            };
            if y.dim != x.dim {
                return Err(ModelError::DimensionMismatch {
                    expected: y.dim.to_string(),
                    actual: x.dim.to_string(),
                });
            }
            Quantity::new(y.value.atan2(x.value), Dimension::ANGLE)
        }
        BuiltinFn::Sqrt => expect_one_arg(&vals, func, root)?.checked_sqrt(),
        BuiltinFn::Abs => expect_one_arg(&vals, func, root)?.checked_abs(),
        BuiltinFn::Min | BuiltinFn::Max => {
            let (first, rest) = vals
                .split_first()
                .filter(|(_, rest)| !rest.is_empty())
                .ok_or_else(|| ModelError::ExprEval {
                    expr: root.to_string(),
                    message: format!("{} expects at least 2 arguments", func.as_str()),
                })?;
            let mut acc = *first;
            for item in rest {
                acc = match func {
                    BuiltinFn::Min => acc.checked_min(*item)?,
                    BuiltinFn::Max => acc.checked_max(*item)?,
                    _ => return Err(ModelError::NonFiniteValue),
                };
            }
            Ok(acc)
        }
        BuiltinFn::Floor | BuiltinFn::Ceil | BuiltinFn::Round => {
            let x = expect_one_arg(&vals, func, root)?;
            require_dimensionless(x)?;
            let out = match func {
                BuiltinFn::Floor => x.value.floor(),
                BuiltinFn::Ceil => x.value.ceil(),
                BuiltinFn::Round => x.value.round(),
                _ => return Err(ModelError::NonFiniteValue),
            };
            Quantity::scalar(out)
        }
    }
}

/// Checks whether `name` is a valid parameter identifier (cannot shadow `pi` or `tau`).
pub fn is_valid_param_name(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_') {
        return false;
    }
    !matches!(name, "pi" | "tau")
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn remaining(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if b.is_ascii_whitespace() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn syntax_error(&self, message: impl Into<String>) -> ModelError {
        ModelError::ExprSyntax {
            expr: self.src.to_string(),
            message: message.into(),
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, ModelError> {
        self.parse_add_sub()
    }

    fn parse_add_sub(&mut self) -> Result<Expr, ModelError> {
        let mut lhs = self.parse_mul_div()?;
        loop {
            self.skip_ws();
            let op = match self.peek() {
                Some(b'+') => BinaryOp::Add,
                Some(b'-') => BinaryOp::Sub,
                _ => break,
            };
            self.pos += 1;
            let rhs = self.parse_mul_div()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_mul_div(&mut self) -> Result<Expr, ModelError> {
        let mut lhs = self.parse_unary()?;
        loop {
            self.skip_ws();
            let op = match self.peek() {
                Some(b'*') => BinaryOp::Mul,
                Some(b'/') => BinaryOp::Div,
                _ => break,
            };
            self.pos += 1;
            let rhs = self.parse_unary()?;
            lhs = Expr::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, ModelError> {
        self.skip_ws();
        match self.peek() {
            Some(b'-') => {
                self.pos += 1;
                let inner = self.parse_unary()?;
                Ok(Expr::Unary {
                    op: UnaryOp::Neg,
                    expr: Box::new(inner),
                })
            }
            Some(b'+') => {
                self.pos += 1;
                let inner = self.parse_unary()?;
                Ok(Expr::Unary {
                    op: UnaryOp::Pos,
                    expr: Box::new(inner),
                })
            }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> Result<Expr, ModelError> {
        let lhs = self.parse_primary()?;
        self.skip_ws();
        if self.peek() == Some(b'^') {
            self.pos += 1;
            let rhs = self.parse_unary()?;
            Ok(Expr::Binary {
                op: BinaryOp::Pow,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            })
        } else {
            Ok(lhs)
        }
    }

    fn parse_primary(&mut self) -> Result<Expr, ModelError> {
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err(self.syntax_error("unexpected end of expression"));
        };
        if b == b'(' {
            self.pos += 1;
            let inner = self.parse_expr()?;
            self.skip_ws();
            if self.peek() != Some(b')') {
                return Err(self.syntax_error("missing closing `)`"));
            }
            self.pos += 1;
            return Ok(inner);
        }
        if b.is_ascii_digit() || b == b'.' {
            return self.parse_number_or_quantity();
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            return self.parse_ident_or_call();
        }
        Err(self.syntax_error(format!("unexpected character `{}`", char::from(b))))
    }

    fn parse_number_or_quantity(&mut self) -> Result<Expr, ModelError> {
        let start = self.pos;
        let mut saw_digit = false;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                saw_digit = true;
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    saw_digit = true;
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }
        if !saw_digit {
            return Err(self.syntax_error("invalid numeric literal"));
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            let exp_start = self.pos;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let mut exp_digits = false;
            while let Some(b) = self.peek() {
                if b.is_ascii_digit() {
                    exp_digits = true;
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if !exp_digits {
                self.pos = exp_start;
            }
        }

        let num_str = &self.src[start..self.pos];
        let value = num_str
            .parse::<f64>()
            .map_err(|_| self.syntax_error(format!("invalid float `{num_str}`")))?;
        if !value.is_finite() {
            return Err(ModelError::NonFiniteValue);
        }

        self.skip_ws();
        if let Some(b) = self.peek()
            && (b.is_ascii_alphabetic() || b == b'_')
        {
            let ident = self.read_ident();
            let unit = parse_unit(ident).map_err(|_| {
                self.syntax_error(format!("unknown unit `{ident}` after numeric literal"))
            })?;
            if unit == Unit::Dimensionless {
                return Ok(Expr::Number(value));
            }
            return Ok(Expr::QuantityLiteral { value, unit });
        }

        Ok(Expr::Number(value))
    }

    fn read_ident(&mut self) -> &'a str {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' {
                self.pos += 1;
            } else {
                break;
            }
        }
        &self.src[start..self.pos]
    }

    fn parse_ident_or_call(&mut self) -> Result<Expr, ModelError> {
        let ident = self.read_ident();
        self.skip_ws();
        if self.peek() == Some(b'(') {
            self.pos += 1;
            let func = BuiltinFn::from_name(ident)
                .ok_or_else(|| self.syntax_error(format!("unknown function `{ident}`")))?;
            let mut args = Vec::new();
            self.skip_ws();
            if self.peek() == Some(b')') {
                return Err(self.syntax_error(format!("function `{ident}` requires arguments")));
            }
            loop {
                args.push(self.parse_expr()?);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => {
                        self.pos += 1;
                    }
                    Some(b')') => {
                        self.pos += 1;
                        break;
                    }
                    _ => {
                        return Err(
                            self.syntax_error(format!("expected `,` or `)` in call to `{ident}`"))
                        );
                    }
                }
            }
            validate_arity(func, args.len(), self.src)?;
            Ok(Expr::Call { func, args })
        } else {
            match ident {
                "pi" => Ok(Expr::Constant(MathConst::Pi)),
                "tau" => Ok(Expr::Constant(MathConst::Tau)),
                _ => Ok(Expr::Param(ident.to_string())),
            }
        }
    }
}

fn validate_arity(func: BuiltinFn, argc: usize, expr: &str) -> Result<(), ModelError> {
    let valid = match func {
        BuiltinFn::Sin
        | BuiltinFn::Cos
        | BuiltinFn::Tan
        | BuiltinFn::Asin
        | BuiltinFn::Acos
        | BuiltinFn::Atan
        | BuiltinFn::Sqrt
        | BuiltinFn::Abs
        | BuiltinFn::Floor
        | BuiltinFn::Ceil
        | BuiltinFn::Round => argc == 1,
        BuiltinFn::Atan2 => argc == 2,
        BuiltinFn::Min | BuiltinFn::Max => argc >= 2,
    };
    if valid {
        Ok(())
    } else {
        Err(ModelError::ExprSyntax {
            expr: expr.to_string(),
            message: format!("invalid argument count {argc} for `{}`", func.as_str()),
        })
    }
}

/// Topologically resolved table of named model parameters and their SI quantities.
#[derive(Debug, Clone, PartialEq)]
pub struct ParameterTable {
    raw_exprs: BTreeMap<String, String>,
    parsed: BTreeMap<String, Expr>,
    values: BTreeMap<String, Quantity>,
    order: Vec<String>,
    default_unit: Unit,
}

impl Default for ParameterTable {
    fn default() -> Self {
        Self {
            raw_exprs: BTreeMap::new(),
            parsed: BTreeMap::new(),
            values: BTreeMap::new(),
            order: Vec::new(),
            default_unit: Unit::Mm,
        }
    }
}

impl ParameterTable {
    /// Creates an empty [`ParameterTable`] defaulting bare lengths to millimeters.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a copy of this parameter table with `default_unit` used for bare numeric lengths.
    #[must_use]
    pub const fn with_default_unit(mut self, default_unit: Unit) -> Self {
        self.default_unit = default_unit;
        self
    }

    /// Returns the document default unit applied to bare numeric lengths.
    #[must_use]
    pub const fn default_unit(&self) -> Unit {
        self.default_unit
    }

    /// Parses and topologically resolves all named parameter expressions using millimeter defaults.
    pub fn from_exprs(raw: &BTreeMap<String, String>) -> Result<Self, ModelError> {
        Self::from_exprs_with_unit(raw, Unit::Mm)
    }

    /// Parses and topologically resolves all named parameter expressions with `default_unit`.
    pub fn from_exprs_with_unit(
        raw: &BTreeMap<String, String>,
        default_unit: Unit,
    ) -> Result<Self, ModelError> {
        let mut parsed = BTreeMap::new();
        let mut deps_map: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut rev_deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut in_degree: BTreeMap<String, usize> = BTreeMap::new();

        for (name, expr_text) in raw {
            if !is_valid_param_name(name) {
                return Err(ModelError::ExprSyntax {
                    expr: expr_text.clone(),
                    message: format!("invalid parameter name `{name}`"),
                });
            }
            let expr = Expr::parse(expr_text)?;
            let refs = expr.referenced_params();
            deps_map.insert(name.clone(), refs);
            rev_deps.entry(name.clone()).or_default();
            parsed.insert(name.clone(), expr);
        }

        for (name, refs) in &deps_map {
            for dep in refs {
                if !parsed.contains_key(dep) {
                    return Err(ModelError::UnknownParameter(dep.clone()));
                }
                if let Some(children) = rev_deps.get_mut(dep) {
                    children.insert(name.clone());
                }
            }
            in_degree.insert(name.clone(), refs.len());
        }

        let mut ready = BTreeSet::new();
        for (name, &deg) in &in_degree {
            if deg == 0 {
                ready.insert(name.clone());
            }
        }

        let mut order = Vec::with_capacity(parsed.len());
        let mut values = BTreeMap::new();

        while let Some(name) = ready.pop_first() {
            if let Some(expr) = parsed.get(&name) {
                let qty = expr.eval(&values)?;
                values.insert(name.clone(), qty);
            }
            order.push(name.clone());
            if let Some(children) = rev_deps.get(&name) {
                for child in children {
                    if let Some(deg) = in_degree.get_mut(child) {
                        *deg -= 1;
                        if *deg == 0 {
                            ready.insert(child.clone());
                        }
                    }
                }
            }
        }

        if order.len() < parsed.len() {
            let unresolved: BTreeSet<String> = parsed
                .keys()
                .filter(|k| !values.contains_key(*k))
                .cloned()
                .collect();
            let cycle = find_param_cycle(&unresolved, &deps_map);
            return Err(ModelError::ParameterCycle(cycle));
        }

        Ok(Self {
            raw_exprs: raw.clone(),
            parsed,
            values,
            order,
            default_unit,
        })
    }

    /// Returns the resolved SI [`Quantity`] for parameter `name`.
    pub fn get(&self, name: &str) -> Option<Quantity> {
        self.values.get(name).copied()
    }

    /// Returns the parsed [`Expr`] for parameter `name`.
    pub fn expr(&self, name: &str) -> Option<&Expr> {
        self.parsed.get(name)
    }

    /// Returns all resolved parameter quantities keyed deterministically by name.
    pub fn values(&self) -> &BTreeMap<String, Quantity> {
        &self.values
    }

    /// Returns the raw expression strings keyed deterministically by name.
    pub fn raw_exprs(&self) -> &BTreeMap<String, String> {
        &self.raw_exprs
    }

    /// Returns the deterministic topological evaluation order of parameter names.
    pub fn eval_order(&self) -> &[String] {
        &self.order
    }

    /// Parses and evaluates an arbitrary expression against the resolved parameter values.
    pub fn eval_expr(&self, expr_text: &str) -> Result<Quantity, ModelError> {
        let expr = Expr::parse(expr_text)?;
        expr.eval(&self.values)
    }
}

fn find_param_cycle(
    unresolved: &BTreeSet<String>,
    deps_map: &BTreeMap<String, BTreeSet<String>>,
) -> Vec<String> {
    let mut state: BTreeMap<String, u8> = BTreeMap::new();
    let mut stack: Vec<String> = Vec::new();

    for start in unresolved {
        if state.get(start).copied().unwrap_or(0) == 0
            && let Some(cycle) =
                dfs_param_cycle(start, unresolved, deps_map, &mut state, &mut stack)
        {
            return cycle;
        }
    }
    Vec::new()
}

fn dfs_param_cycle(
    node: &str,
    unresolved: &BTreeSet<String>,
    deps_map: &BTreeMap<String, BTreeSet<String>>,
    state: &mut BTreeMap<String, u8>,
    stack: &mut Vec<String>,
) -> Option<Vec<String>> {
    state.insert(node.to_string(), 1);
    stack.push(node.to_string());

    if let Some(deps) = deps_map.get(node) {
        for dep in deps {
            if !unresolved.contains(dep) {
                continue;
            }
            match state.get(dep).copied().unwrap_or(0) {
                1 => {
                    if let Some(pos) = stack.iter().position(|item| item == dep) {
                        let mut cycle = stack[pos..].to_vec();
                        cycle.push(dep.clone());
                        return Some(cycle);
                    }
                }
                0 => {
                    if let Some(cycle) = dfs_param_cycle(dep, unresolved, deps_map, state, stack) {
                        return Some(cycle);
                    }
                }
                _ => {}
            }
        }
    }

    stack.pop();
    state.insert(node.to_string(), 2);
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::units::to_unit;

    #[test]
    fn expr_parses_formats_and_evaluates_with_units() -> Result<(), Box<dyn std::error::Error>> {
        let expr = Expr::parse("2 * (10 mm + 1.5 in) - sqrt(4 mm ^ 2)")?;
        let formatted = expr.to_string();
        let reparsed = Expr::parse(&formatted)?;
        assert_eq!(expr, reparsed);

        let qty = expr.eval(&BTreeMap::new())?;
        let expected_mm = 2.0 * (10.0 + 1.5 * 25.4) - 4.0;
        assert!((to_unit(qty, Unit::Mm)? - expected_mm).abs() < 1e-10);

        let scaled_sqrt = Expr::parse("sqrt(4 * (1 mm) ^ 2)")?.eval(&BTreeMap::new())?;
        assert!((to_unit(scaled_sqrt, Unit::Mm)? - 2.0).abs() < 1e-12);

        let trig = Expr::parse("sin(30 deg) + cos(0 rad) + atan2(10 mm, 10 mm) / (45 deg)")?;
        let trig_qty = trig.eval(&BTreeMap::new())?;
        assert_eq!(trig_qty.dim, Dimension::DIMENSIONLESS);
        assert!((trig_qty.value - 2.5).abs() < 1e-12);

        let funcs = Expr::parse("min(10 mm, 0.5 in) + max(2 mm, 3 mm) + abs(-1 mm)")?;
        let funcs_qty = funcs.eval(&BTreeMap::new())?;
        assert!((to_unit(funcs_qty, Unit::Mm)? - 14.0).abs() < 1e-12);

        let rounding = Expr::parse("floor(2.9) + ceil(2.1) + round(2.6) + pi / tau")?;
        let rounding_qty = rounding.eval(&BTreeMap::new())?;
        assert!((rounding_qty.value - 8.5).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn parameter_table_toposorts_and_detects_cycles() -> Result<(), Box<dyn std::error::Error>> {
        let mut raw = BTreeMap::new();
        raw.insert("area".to_string(), "width * height".to_string());
        raw.insert("height".to_string(), "width / 2".to_string());
        raw.insert("width".to_string(), "20 mm".to_string());

        let table = ParameterTable::from_exprs(&raw)?;
        assert_eq!(table.eval_order(), &["width", "height", "area"]);
        let area = table.get("area").ok_or("missing area")?;
        assert_eq!(area.dim.length, 2);
        assert!((area.value - 0.02 * 0.01).abs() < 1e-12);

        let mut cyc = BTreeMap::new();
        cyc.insert("a".to_string(), "b + 1 mm".to_string());
        cyc.insert("b".to_string(), "c * 2".to_string());
        cyc.insert("c".to_string(), "a - 1 mm".to_string());
        let err = ParameterTable::from_exprs(&cyc);
        assert!(
            matches!(err, Err(ModelError::ParameterCycle(ref path)) if path.len() == 4 && path.first() == path.last())
        );

        let mut bad_dim = BTreeMap::new();
        bad_dim.insert("bad".to_string(), "10 mm + 45 deg".to_string());
        assert!(matches!(
            ParameterTable::from_exprs(&bad_dim),
            Err(ModelError::DimensionMismatch { .. })
        ));
        Ok(())
    }
}
