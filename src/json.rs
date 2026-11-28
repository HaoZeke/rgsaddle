//! A small JSON reader for the records rgsaddle and its dependents read.
//!
//! It reads the strain-response and LAMMPS thermostat records here and
//! the defect-pair records of rgflux: numbers, strings, arrays, objects
//! and the three literals, with no serializer and no streaming. Errors
//! are [`SaddleError::Invalid`] with a short reason.

use crate::cell_log::M3;
use crate::elastic::Quadrupole;
use crate::error::SaddleError;

/// A parsed JSON value.
///
/// `true` and `false` read as [`Json::Num`] 1 and 0. Object members keep
/// their order and duplicates; [`obj_get`] returns the first.
#[derive(Clone, Debug)]
pub enum Json {
    /// `null`.
    Null,
    /// A number, or a boolean as 1 or 0.
    Num(f64),
    /// A string, with its escapes resolved.
    Str(String),
    /// An array.
    Arr(Vec<Json>),
    /// An object, as name and value pairs in document order.
    Obj(Vec<(String, Json)>),
}

impl Json {
    /// The members of an object, or `None`.
    pub fn as_object(&self) -> Option<&[(String, Json)]> {
        match self {
            Self::Obj(pairs) => Some(pairs),
            _ => None,
        }
    }

    /// The items of an array, or `None`.
    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Self::Arr(items) => Some(items),
            _ => None,
        }
    }

    /// A number, or `None`.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(value) => Some(*value),
            _ => None,
        }
    }

    /// A string, or `None`.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(text) => Some(text),
            _ => None,
        }
    }

    /// A 3x3 array of numbers, rows outermost, or `None`.
    pub fn as_matrix(&self) -> Option<M3> {
        let rows = self.as_array()?;
        if rows.len() != 3 {
            return None;
        }
        let mut out = [[0.0; 3]; 3];
        for (i, row) in rows.iter().enumerate() {
            let cols = row.as_array()?;
            if cols.len() != 3 {
                return None;
            }
            for (j, value) in cols.iter().enumerate() {
                out[i][j] = value.as_f64()?;
            }
        }
        Some(out)
    }

    /// A 3x3x3 array of numbers, first index outermost, or `None`.
    pub fn as_moment(&self) -> Option<Quadrupole> {
        let rows = self.as_array()?;
        if rows.len() != 3 {
            return None;
        }
        let mut out = [[[0.0; 3]; 3]; 3];
        for (i, row) in rows.iter().enumerate() {
            let mid = row.as_array()?;
            if mid.len() != 3 {
                return None;
            }
            for (j, layer) in mid.iter().enumerate() {
                let cols = layer.as_array()?;
                if cols.len() != 3 {
                    return None;
                }
                for (k, value) in cols.iter().enumerate() {
                    out[i][j][k] = value.as_f64()?;
                }
            }
        }
        Some(out)
    }
}

/// The value of the first member of `obj` named `key`.
pub fn obj_get<'a>(obj: &'a [(String, Json)], key: &str) -> Option<&'a Json> {
    obj.iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value)
}

/// The number at `key`, or [`SaddleError::Invalid`] naming the key.
pub fn required_f64(obj: &[(String, Json)], key: &str) -> Result<f64, SaddleError> {
    obj_get(obj, key)
        .and_then(Json::as_f64)
        .ok_or_else(|| SaddleError::Invalid(format!("json is missing the number {key}")))
}

/// The string at `key`, or [`SaddleError::Invalid`] naming the key.
pub fn required_str<'a>(obj: &'a [(String, Json)], key: &str) -> Result<&'a str, SaddleError> {
    obj_get(obj, key)
        .and_then(Json::as_str)
        .ok_or_else(|| SaddleError::Invalid(format!("json is missing the string {key}")))
}

/// The 3x3 matrix at `key`, or [`SaddleError::Invalid`] naming the key.
pub fn required_matrix(obj: &[(String, Json)], key: &str) -> Result<M3, SaddleError> {
    obj_get(obj, key)
        .and_then(Json::as_matrix)
        .ok_or_else(|| SaddleError::Invalid(format!("json is missing the matrix {key}")))
}

struct Parser<'a> {
    bytes: &'a [u8],
    index: usize,
}

/// Parse one JSON document, refusing trailing data with
/// [`SaddleError::Invalid`].
pub fn parse_json(text: &str) -> Result<Json, SaddleError> {
    let mut parser = Parser {
        bytes: text.as_bytes(),
        index: 0,
    };
    let value = parser.parse_value()?;
    parser.skip();
    if parser.index != parser.bytes.len() {
        return Err(SaddleError::Invalid(
            "trailing data after the json document".into(),
        ));
    }
    Ok(value)
}

impl<'a> Parser<'a> {
    fn skip(&mut self) {
        while self.index < self.bytes.len() && self.bytes[self.index].is_ascii_whitespace() {
            self.index += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip();
        self.bytes.get(self.index).copied()
    }

    fn eat(&mut self, expected: u8) -> Result<(), SaddleError> {
        if self.peek() != Some(expected) {
            return Err(SaddleError::Invalid("unexpected json token".into()));
        }
        self.index += 1;
        Ok(())
    }

    fn parse_value(&mut self) -> Result<Json, SaddleError> {
        match self.peek() {
            Some(b'n') => self.parse_literal(b"null", Json::Null),
            Some(b't') => self.parse_literal(b"true", Json::Num(1.0)),
            Some(b'f') => self.parse_literal(b"false", Json::Num(0.0)),
            Some(b'"') => Ok(Json::Str(self.parse_string()?)),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'-') | Some(b'+') | Some(b'0'..=b'9') => Ok(Json::Num(self.parse_number()?)),
            _ => Err(SaddleError::Invalid("invalid json value".into())),
        }
    }

    fn parse_literal(&mut self, literal: &[u8], value: Json) -> Result<Json, SaddleError> {
        if self.bytes[self.index..].starts_with(literal) {
            self.index += literal.len();
            Ok(value)
        } else {
            Err(SaddleError::Invalid("invalid json literal".into()))
        }
    }

    fn parse_array(&mut self) -> Result<Json, SaddleError> {
        self.eat(b'[')?;
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.index += 1;
            return Ok(Json::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            match self.peek() {
                Some(b',') => self.index += 1,
                Some(b']') => {
                    self.index += 1;
                    break;
                }
                _ => return Err(SaddleError::Invalid("unclosed json array".into())),
            }
        }
        Ok(Json::Arr(items))
    }

    fn parse_object(&mut self) -> Result<Json, SaddleError> {
        self.eat(b'{')?;
        let mut pairs = Vec::new();
        if self.peek() == Some(b'}') {
            self.index += 1;
            return Ok(Json::Obj(pairs));
        }
        loop {
            if self.peek() != Some(b'"') {
                return Err(SaddleError::Invalid(
                    "json object key must be a string".into(),
                ));
            }
            let key = self.parse_string()?;
            self.eat(b':')?;
            pairs.push((key, self.parse_value()?));
            match self.peek() {
                Some(b',') => self.index += 1,
                Some(b'}') => {
                    self.index += 1;
                    break;
                }
                _ => return Err(SaddleError::Invalid("unclosed json object".into())),
            }
        }
        Ok(Json::Obj(pairs))
    }

    fn parse_string(&mut self) -> Result<String, SaddleError> {
        self.eat(b'"')?;
        let mut out = String::new();
        while self.index < self.bytes.len() {
            let byte = self.bytes[self.index];
            self.index += 1;
            match byte {
                b'"' => return Ok(out),
                b'\\' => {
                    let escaped = self
                        .bytes
                        .get(self.index)
                        .copied()
                        .ok_or_else(|| SaddleError::Invalid("truncated json string".into()))?;
                    self.index += 1;
                    match escaped {
                        b'"' | b'\\' | b'/' => out.push(escaped as char),
                        b'n' => out.push('\n'),
                        _ => {
                            return Err(SaddleError::Invalid(
                                "unsupported json string escape".into(),
                            ));
                        }
                    }
                }
                _ => out.push(byte as char),
            }
        }
        Err(SaddleError::Invalid("truncated json string".into()))
    }

    fn parse_number(&mut self) -> Result<f64, SaddleError> {
        let start = self.index;
        if matches!(self.bytes.get(self.index), Some(b'+' | b'-')) {
            self.index += 1;
        }
        while matches!(self.bytes.get(self.index), Some(b'0'..=b'9')) {
            self.index += 1;
        }
        if self.bytes.get(self.index) == Some(&b'.') {
            self.index += 1;
            while matches!(self.bytes.get(self.index), Some(b'0'..=b'9')) {
                self.index += 1;
            }
        }
        if matches!(self.bytes.get(self.index), Some(b'e' | b'E')) {
            self.index += 1;
            if matches!(self.bytes.get(self.index), Some(b'+' | b'-')) {
                self.index += 1;
            }
            while matches!(self.bytes.get(self.index), Some(b'0'..=b'9')) {
                self.index += 1;
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.index])
            .map_err(|_| SaddleError::Invalid("invalid json number".into()))?;
        text.parse::<f64>()
            .map_err(|_| SaddleError::Invalid(format!("invalid json number {text}")))
    }
}
