//! Lexer for the Tethys `--!strict` Luau grammar subset.
//!
//! # Supported Lexical Subset
//! - **Keywords:** `and`, `break`, `continue`, `do`, `else`, `elseif`, `end`, `false`, `for`,
//!   `function`, `if`, `in`, `local`, `nil`, `not`, `or`, `repeat`, `return`, `then`, `true`,
//!   `until`, `while`.
//! - **Contextual keywords:** `type` and `export` are lexed as [`TokenKind::Ident`] so they can
//!   still be used as identifiers (e.g., calling `type(x)` or accessing `obj.type`) and are
//!   recognized contextually by the parser.
//! - **Numbers:** Decimal (with optional fractional part, exponent, and `_` separators),
//!   hexadecimal (`0x...`), and binary (`0b...`).
//! - **Strings:** Single- and double-quoted strings with Luau escape sequences, plus long bracket
//!   strings (`[[...]]`, `[=[...]=]`, etc.).
//! - **Comments:** Line comments (`-- ...`) and long block comments (`--[[...]]`, `--[=[...]=]`).
//! - **Operators and punctuation:** `+`, `-`, `*`, `/`, `//`, `%`, `^`, `#`, `==`, `~=`, `<=`,
//!   `>=`, `<`, `>`, `=`, `+=`, `-=`, `*=`, `/=`, `//=`, `%=`, `^=`, `..=`, `..`, `...`, `::`,
//!   `->`, `:`, `.`, `,`, `;`, `?`, `|`, `&`, `(`, `)`, `{`, `}`, `[`, `]`.
//!
//! # Unsupported Lexical Constructs (Explicit Diagnostics)
//! - Backtick interpolated strings (`` `...` ``) emit `UNSUPPORTED_SYNTAX` instead of being
//!   silently misparsed.
//! - Any unrecognized character or attribute sigil (such as `@`, `$`, `\`, `!`, or standalone `~`)
//!   emits `UNSUPPORTED_SYNTAX`.
//! - Malformed literals (unterminated strings/block comments, invalid numeric prefixes) emit
//!   `SYNTAX_ERROR`.

use crate::error::{DiagnosticSeverity, ScriptDiagnostic};

/// Lexical token kind for the Tethys `--!strict` Luau subset.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum TokenKind {
    // Keywords
    And,
    Break,
    Continue,
    Do,
    Else,
    ElseIf,
    End,
    False,
    For,
    Function,
    If,
    In,
    Local,
    Nil,
    Not,
    Or,
    Repeat,
    Return,
    Then,
    True,
    Until,
    While,

    // Identifiers and literals
    Ident(String),
    Number(String),
    StringLit(String),

    // Operators and punctuation
    Plus,
    Minus,
    Star,
    Slash,
    SlashSlash,
    Percent,
    Caret,
    Hash,
    EqEq,
    TildeEq,
    LtEq,
    GtEq,
    Lt,
    Gt,
    Eq,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    SlashSlashEq,
    PercentEq,
    CaretEq,
    DotDotEq,
    DotDot,
    DotDotDot,
    ColonColon,
    Arrow,
    Colon,
    Dot,
    Comma,
    Semicolon,
    Question,
    Pipe,
    Amp,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,

    /// End of token stream.
    Eof,
}

/// A single lexed token tagged with its 1-based source line number.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Token {
    pub(crate) kind: TokenKind,
    pub(crate) line: u32,
}

/// Output of lexing a Luau source file.
#[derive(Clone, Debug)]
pub(crate) struct LexOutput {
    pub(crate) tokens: Vec<Token>,
    pub(crate) diagnostics: Vec<ScriptDiagnostic>,
}

/// Tokenizes `source` into Luau tokens and deterministic diagnostics.
pub(crate) fn tokenize(file: &str, source: &str) -> LexOutput {
    let mut lexer = Lexer::new(file, source);
    lexer.run();
    LexOutput {
        tokens: lexer.tokens,
        diagnostics: lexer.diagnostics,
    }
}

struct Lexer<'a> {
    file: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: u32,
    tokens: Vec<Token>,
    diagnostics: Vec<ScriptDiagnostic>,
}

impl<'a> Lexer<'a> {
    fn new(file: &'a str, source: &'a str) -> Self {
        let trimmed = source.strip_prefix('\u{FEFF}').unwrap_or(source);
        Self {
            file,
            bytes: trimmed.as_bytes(),
            pos: 0,
            line: 1,
            tokens: Vec::new(),
            diagnostics: Vec::new(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    fn advance(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        if b == b'\n' {
            self.line = self.line.saturating_add(1);
        }
        Some(b)
    }

    fn push_diag(
        &mut self,
        code: &'static str,
        line: u32,
        message: impl Into<String>,
        hint: Option<&'static str>,
    ) {
        self.diagnostics.push(ScriptDiagnostic {
            code: code.to_owned(),
            severity: DiagnosticSeverity::Error,
            file: self.file.to_owned(),
            line: Some(line),
            message: message.into(),
            hint: hint.map(str::to_owned),
        });
    }

    fn run(&mut self) {
        while let Some(b) = self.peek() {
            // Skip ASCII whitespace
            if b.is_ascii_whitespace() {
                self.advance();
                continue;
            }

            let tok_line = self.line;

            // Comments: `--`
            if b == b'-' && self.peek_at(1) == Some(b'-') {
                self.advance();
                self.advance();
                if self.peek() == Some(b'[') {
                    if let Some(level) = self.try_open_long_bracket() {
                        self.skip_long_bracket_body(level, tok_line, "block comment");
                        continue;
                    }
                }
                while let Some(c) = self.peek() {
                    if c == b'\n' {
                        break;
                    }
                    self.advance();
                }
                continue;
            }

            // Identifiers and keywords
            if b.is_ascii_alphabetic() || b == b'_' {
                let start = self.pos;
                self.advance();
                while let Some(c) = self.peek() {
                    if c.is_ascii_alphanumeric() || c == b'_' {
                        self.advance();
                    } else {
                        break;
                    }
                }
                let text = core::str::from_utf8(&self.bytes[start..self.pos]).unwrap_or("");
                let kind = keyword_or_ident(text);
                self.tokens.push(Token {
                    kind,
                    line: tok_line,
                });
                continue;
            }

            // Numbers: digit or `.digit`
            if b.is_ascii_digit()
                || (b == b'.' && self.peek_at(1).is_some_and(|n| n.is_ascii_digit()))
            {
                self.lex_number(tok_line);
                continue;
            }

            // Short quoted strings
            if b == b'"' || b == b'\'' {
                self.lex_short_string(b, tok_line);
                continue;
            }

            // Backtick interpolated strings (explicitly unsupported)
            if b == b'`' {
                self.lex_unsupported_backtick_string(tok_line);
                continue;
            }

            // Long bracket string `[=[...]=]` or `[`
            if b == b'[' {
                if let Some(level) = self.try_open_long_bracket() {
                    if let Some(content) = self.read_long_bracket_string(level, tok_line) {
                        self.tokens.push(Token {
                            kind: TokenKind::StringLit(content),
                            line: tok_line,
                        });
                    }
                    continue;
                }
                self.advance();
                self.tokens.push(Token {
                    kind: TokenKind::LBracket,
                    line: tok_line,
                });
                continue;
            }

            // Operators and punctuation
            if let Some(kind) = self.try_lex_operator(b) {
                self.tokens.push(Token {
                    kind,
                    line: tok_line,
                });
                continue;
            }

            // Unrecognized character / token
            let ch = self.consume_utf8_char();
            self.push_diag(
                "UNSUPPORTED_SYNTAX",
                tok_line,
                format!("unsupported token or character '{ch}' in Tethys --!strict Luau subset"),
                Some(
                    "remove unsupported Luau syntax or replace with standard --!strict constructs",
                ),
            );
        }

        self.tokens.push(Token {
            kind: TokenKind::Eof,
            line: self.line,
        });
    }

    fn consume_utf8_char(&mut self) -> char {
        let Some(&b) = self.bytes.get(self.pos) else {
            return '?';
        };
        if b < 0x80 {
            self.pos += 1;
            if b == b'\n' {
                self.line = self.line.saturating_add(1);
            }
            return char::from(b);
        }

        // Decode at most 4 bytes so multibyte UTF-8 decoding stays strictly O(1) per character.
        let end = (self.pos + 4).min(self.bytes.len());
        let window = &self.bytes[self.pos..end];
        let valid_slice = match core::str::from_utf8(window) {
            Ok(s) => s,
            Err(err) => {
                let valid_len = err.valid_up_to();
                if valid_len > 0 {
                    core::str::from_utf8(&window[..valid_len]).unwrap_or("")
                } else {
                    ""
                }
            }
        };
        if let Some(ch) = valid_slice.chars().next() {
            self.pos += ch.len_utf8();
            return ch;
        }

        self.pos += 1;
        char::from(b)
    }

    fn try_open_long_bracket(&mut self) -> Option<usize> {
        if self.peek() != Some(b'[') {
            return None;
        }
        let mut idx = 1;
        while self.peek_at(idx) == Some(b'=') {
            idx += 1;
        }
        if self.peek_at(idx) == Some(b'[') {
            let level = idx - 1;
            for _ in 0..=idx {
                self.advance();
            }
            Some(level)
        } else {
            None
        }
    }

    fn is_close_long_bracket(&self, level: usize) -> bool {
        if self.peek() != Some(b']') {
            return false;
        }
        for i in 1..=level {
            if self.peek_at(i) != Some(b'=') {
                return false;
            }
        }
        self.peek_at(level + 1) == Some(b']')
    }

    fn skip_long_bracket_body(&mut self, level: usize, start_line: u32, label: &str) {
        while self.peek().is_some() {
            if self.is_close_long_bracket(level) {
                for _ in 0..(level + 2) {
                    self.advance();
                }
                return;
            }
            self.advance();
        }
        self.push_diag(
            "SYNTAX_ERROR",
            start_line,
            format!("unterminated {label}"),
            Some("close the long bracket delimiter with matching ']'"),
        );
    }

    fn read_long_bracket_string(&mut self, level: usize, start_line: u32) -> Option<String> {
        // Luau strips an immediately following newline inside long strings.
        if self.peek() == Some(b'\r') && self.peek_at(1) == Some(b'\n') {
            self.advance();
            self.advance();
        } else if self.peek() == Some(b'\n') {
            self.advance();
        }
        let content_start = self.pos;
        while self.peek().is_some() {
            if self.is_close_long_bracket(level) {
                let content_end = self.pos;
                for _ in 0..(level + 2) {
                    self.advance();
                }
                let text =
                    String::from_utf8_lossy(&self.bytes[content_start..content_end]).into_owned();
                return Some(text);
            }
            self.advance();
        }
        self.push_diag(
            "SYNTAX_ERROR",
            start_line,
            "unterminated long bracket string literal",
            Some("close the long string with matching ']' delimiter"),
        );
        None
    }

    fn lex_short_string(&mut self, quote: u8, start_line: u32) {
        self.advance(); // opening quote
        let mut out = String::new();
        while let Some(b) = self.peek() {
            if b == quote {
                self.advance();
                self.tokens.push(Token {
                    kind: TokenKind::StringLit(out),
                    line: start_line,
                });
                return;
            }
            if b == b'\n' || b == b'\r' {
                self.push_diag(
                    "SYNTAX_ERROR",
                    start_line,
                    "unterminated string literal",
                    Some("close the string literal on the same line or use [[...]]"),
                );
                return;
            }
            if b == b'\\' {
                self.advance();
                match self.peek() {
                    Some(b'a') => {
                        self.advance();
                        out.push('\x07');
                    }
                    Some(b'b') => {
                        self.advance();
                        out.push('\x08');
                    }
                    Some(b'f') => {
                        self.advance();
                        out.push('\x0C');
                    }
                    Some(b'n') => {
                        self.advance();
                        out.push('\n');
                    }
                    Some(b'r') => {
                        self.advance();
                        out.push('\r');
                    }
                    Some(b't') => {
                        self.advance();
                        out.push('\t');
                    }
                    Some(b'v') => {
                        self.advance();
                        out.push('\x0B');
                    }
                    Some(b'\\') => {
                        self.advance();
                        out.push('\\');
                    }
                    Some(b'"') => {
                        self.advance();
                        out.push('"');
                    }
                    Some(b'\'') => {
                        self.advance();
                        out.push('\'');
                    }
                    Some(b'\n') => {
                        self.advance();
                        out.push('\n');
                    }
                    Some(b'\r') => {
                        self.advance();
                        if self.peek() == Some(b'\n') {
                            self.advance();
                        }
                        out.push('\n');
                    }
                    Some(b'z') => {
                        self.advance();
                        while let Some(ws) = self.peek() {
                            if ws.is_ascii_whitespace() {
                                self.advance();
                            } else {
                                break;
                            }
                        }
                    }
                    Some(b'x') => {
                        self.advance();
                        let h1 = self.peek().and_then(hex_val);
                        let h2 = self.peek_at(1).and_then(hex_val);
                        if let (Some(a), Some(c)) = (h1, h2) {
                            self.advance();
                            self.advance();
                            out.push(char::from((a << 4) | c));
                        } else {
                            self.push_diag(
                                "SYNTAX_ERROR",
                                self.line,
                                "invalid hexadecimal escape sequence in string literal",
                                None,
                            );
                        }
                    }
                    Some(b'u') if self.peek_at(1) == Some(b'{') => {
                        self.advance();
                        self.advance();
                        let mut val: u32 = 0;
                        let mut digits = 0usize;
                        while let Some(c) = self.peek() {
                            if c == b'}' {
                                self.advance();
                                break;
                            }
                            if let Some(d) = hex_val(c) {
                                val = val.saturating_mul(16).saturating_add(u32::from(d));
                                digits += 1;
                                self.advance();
                            } else {
                                break;
                            }
                        }
                        if digits > 0 {
                            if let Some(ch) = char::from_u32(val) {
                                out.push(ch);
                            }
                        }
                    }
                    Some(d) if d.is_ascii_digit() => {
                        let mut val: u32 = 0;
                        for _ in 0..3 {
                            if let Some(c) = self.peek() {
                                if c.is_ascii_digit() {
                                    val = val * 10 + u32::from(c - b'0');
                                    self.advance();
                                } else {
                                    break;
                                }
                            }
                        }
                        if let Ok(byte) = u8::try_from(val) {
                            out.push(char::from(byte));
                        }
                    }
                    Some(_) => {
                        let ch = self.consume_utf8_char();
                        out.push(ch);
                    }
                    None => {
                        self.push_diag(
                            "SYNTAX_ERROR",
                            start_line,
                            "unterminated string escape at end of file",
                            None,
                        );
                        return;
                    }
                }
            } else {
                let ch = self.consume_utf8_char();
                out.push(ch);
            }
        }
        self.push_diag(
            "SYNTAX_ERROR",
            start_line,
            "unterminated string literal",
            Some("close the string literal with a matching quote"),
        );
    }

    fn lex_unsupported_backtick_string(&mut self, start_line: u32) {
        self.push_diag(
            "UNSUPPORTED_SYNTAX",
            start_line,
            "backtick interpolated strings (`...`) are not supported in the Tethys --!strict Luau subset",
            Some("use string.format(...) or standard quoted string literals instead"),
        );
        self.advance(); // opening '`'
        let mut brace_depth: u32 = 0;
        while let Some(b) = self.peek() {
            if b == b'\\' {
                self.advance();
                self.advance();
                continue;
            }
            if b == b'{' {
                brace_depth = brace_depth.saturating_add(1);
                self.advance();
                continue;
            }
            if b == b'}' && brace_depth > 0 {
                brace_depth -= 1;
                self.advance();
                continue;
            }
            if b == b'`' && brace_depth == 0 {
                self.advance();
                break;
            }
            if b == b'\n' && brace_depth == 0 {
                break;
            }
            self.advance();
        }
        // Push a placeholder string literal so downstream parser does not cascade syntax noise.
        self.tokens.push(Token {
            kind: TokenKind::StringLit(String::new()),
            line: start_line,
        });
    }

    fn lex_number(&mut self, start_line: u32) {
        let start = self.pos;

        // Hex `0x...` or Binary `0b...`
        if self.peek() == Some(b'0') {
            match self.peek_at(1) {
                Some(b'x' | b'X') => {
                    self.advance();
                    self.advance();
                    let mut digits = 0usize;
                    while let Some(c) = self.peek() {
                        if c.is_ascii_hexdigit() {
                            digits += 1;
                            self.advance();
                        } else if c == b'_' {
                            self.advance();
                        } else {
                            break;
                        }
                    }
                    if digits == 0 {
                        self.push_diag(
                            "SYNTAX_ERROR",
                            start_line,
                            "malformed hexadecimal number literal",
                            None,
                        );
                    }
                    let text = core::str::from_utf8(&self.bytes[start..self.pos]).unwrap_or("0");
                    self.tokens.push(Token {
                        kind: TokenKind::Number(text.to_owned()),
                        line: start_line,
                    });
                    return;
                }
                Some(b'b' | b'B') => {
                    self.advance();
                    self.advance();
                    let mut digits = 0usize;
                    while let Some(c) = self.peek() {
                        if c == b'0' || c == b'1' {
                            digits += 1;
                            self.advance();
                        } else if c == b'_' {
                            self.advance();
                        } else {
                            break;
                        }
                    }
                    if digits == 0 {
                        self.push_diag(
                            "SYNTAX_ERROR",
                            start_line,
                            "malformed binary number literal",
                            None,
                        );
                    }
                    let text = core::str::from_utf8(&self.bytes[start..self.pos]).unwrap_or("0");
                    self.tokens.push(Token {
                        kind: TokenKind::Number(text.to_owned()),
                        line: start_line,
                    });
                    return;
                }
                _ => {}
            }
        }

        // Decimal integer part
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() || c == b'_' {
                self.advance();
            } else {
                break;
            }
        }

        // Fractional part (careful not to consume `..`)
        if self.peek() == Some(b'.') && self.peek_at(1) != Some(b'.') {
            self.advance();
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() || c == b'_' {
                    self.advance();
                } else {
                    break;
                }
            }
        }

        // Exponent part
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.advance();
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.advance();
            }
            let mut exp_digits = 0usize;
            while let Some(c) = self.peek() {
                if c.is_ascii_digit() {
                    exp_digits += 1;
                    self.advance();
                } else if c == b'_' {
                    self.advance();
                } else {
                    break;
                }
            }
            if exp_digits == 0 {
                self.push_diag(
                    "SYNTAX_ERROR",
                    start_line,
                    "malformed exponent in number literal",
                    None,
                );
            }
        }

        let text = core::str::from_utf8(&self.bytes[start..self.pos]).unwrap_or("0");
        self.tokens.push(Token {
            kind: TokenKind::Number(text.to_owned()),
            line: start_line,
        });
    }

    fn try_lex_operator(&mut self, b: u8) -> Option<TokenKind> {
        let b1 = self.peek_at(1);
        let b2 = self.peek_at(2);

        // 3-character operators
        match (b, b1, b2) {
            (b'.', Some(b'.'), Some(b'.')) => {
                self.advance();
                self.advance();
                self.advance();
                return Some(TokenKind::DotDotDot);
            }
            (b'.', Some(b'.'), Some(b'=')) => {
                self.advance();
                self.advance();
                self.advance();
                return Some(TokenKind::DotDotEq);
            }
            (b'/', Some(b'/'), Some(b'=')) => {
                self.advance();
                self.advance();
                self.advance();
                return Some(TokenKind::SlashSlashEq);
            }
            _ => {}
        }

        // 2-character operators
        let two = match (b, b1) {
            (b'/', Some(b'/')) => Some(TokenKind::SlashSlash),
            (b'=', Some(b'=')) => Some(TokenKind::EqEq),
            (b'~', Some(b'=')) => Some(TokenKind::TildeEq),
            (b'<', Some(b'=')) => Some(TokenKind::LtEq),
            (b'>', Some(b'=')) => Some(TokenKind::GtEq),
            (b'+', Some(b'=')) => Some(TokenKind::PlusEq),
            (b'-', Some(b'=')) => Some(TokenKind::MinusEq),
            (b'*', Some(b'=')) => Some(TokenKind::StarEq),
            (b'/', Some(b'=')) => Some(TokenKind::SlashEq),
            (b'%', Some(b'=')) => Some(TokenKind::PercentEq),
            (b'^', Some(b'=')) => Some(TokenKind::CaretEq),
            (b'.', Some(b'.')) => Some(TokenKind::DotDot),
            (b':', Some(b':')) => Some(TokenKind::ColonColon),
            (b'-', Some(b'>')) => Some(TokenKind::Arrow),
            _ => None,
        };
        if let Some(kind) = two {
            self.advance();
            self.advance();
            return Some(kind);
        }

        // 1-character operators and punctuation
        let one = match b {
            b'+' => Some(TokenKind::Plus),
            b'-' => Some(TokenKind::Minus),
            b'*' => Some(TokenKind::Star),
            b'/' => Some(TokenKind::Slash),
            b'%' => Some(TokenKind::Percent),
            b'^' => Some(TokenKind::Caret),
            b'#' => Some(TokenKind::Hash),
            b'<' => Some(TokenKind::Lt),
            b'>' => Some(TokenKind::Gt),
            b'=' => Some(TokenKind::Eq),
            b':' => Some(TokenKind::Colon),
            b'.' => Some(TokenKind::Dot),
            b',' => Some(TokenKind::Comma),
            b';' => Some(TokenKind::Semicolon),
            b'?' => Some(TokenKind::Question),
            b'|' => Some(TokenKind::Pipe),
            b'&' => Some(TokenKind::Amp),
            b'(' => Some(TokenKind::LParen),
            b')' => Some(TokenKind::RParen),
            b'{' => Some(TokenKind::LBrace),
            b'}' => Some(TokenKind::RBrace),
            b']' => Some(TokenKind::RBracket),
            _ => None,
        };
        if let Some(kind) = one {
            self.advance();
            return Some(kind);
        }
        None
    }
}

fn keyword_or_ident(text: &str) -> TokenKind {
    match text {
        "and" => TokenKind::And,
        "break" => TokenKind::Break,
        "continue" => TokenKind::Continue,
        "do" => TokenKind::Do,
        "else" => TokenKind::Else,
        "elseif" => TokenKind::ElseIf,
        "end" => TokenKind::End,
        "false" => TokenKind::False,
        "for" => TokenKind::For,
        "function" => TokenKind::Function,
        "if" => TokenKind::If,
        "in" => TokenKind::In,
        "local" => TokenKind::Local,
        "nil" => TokenKind::Nil,
        "not" => TokenKind::Not,
        "or" => TokenKind::Or,
        "repeat" => TokenKind::Repeat,
        "return" => TokenKind::Return,
        "then" => TokenKind::Then,
        "true" => TokenKind::True,
        "until" => TokenKind::Until,
        "while" => TokenKind::While,
        _ => TokenKind::Ident(text.to_owned()),
    }
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
