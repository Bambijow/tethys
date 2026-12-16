//! Recursive-descent parser and AST for the Tethys `--!strict` Luau grammar subset.
//!
//! # Supported Grammar Subset
//! - **Statements:**
//!   - `local name[: Type], ... [= expr, ...]`
//!   - `local function name(params)[: RetType] block end`
//!   - `function name[.field...][:method](params)[: RetType] block end`
//!   - `type Name = TypeExpr` and `export type Name = TypeExpr`
//!   - Assignment (`lvalue[, ...] = expr[, ...]`) and compound assignment (`+=`, `-=`, `*=`, `/=`,
//!     `//=`, `%=`, `^=`, `..=`)
//!   - Function call statements (`foo(...)`, `obj:method(...)`)
//!   - Control flow: `if ... then ... (elseif ... then ...)* (else ...)? end`, `while ... do ... end`,
//!     `repeat ... until ...`, numeric `for`, generic `for`, `do ... end`, `return`, `break`,
//!     `continue`, empty `;`.
//! - **Expressions:**
//!   - Literals (`nil`, `true`, `false`, numbers, strings), identifiers, `...`
//!   - Table constructors `{ [k] = v, name = v, expr }`
//!   - Anonymous functions `function(params)[: RetType] block end`
//!   - Inline `if` expressions `if cond then e1 (elseif cond then e2)* else e3`
//!   - Full Lua unary/binary precedence (`-`, `not`, `#`, `^`, `*`, `/`, `//`, `%`, `+`, `-`, `..`,
//!     comparisons, `and`, `or`), type casts `expr :: TypeExpr`, and postfix chains (`.field`,
//!     `[index]`, `(args)`, `:method(args)`).
//! - **Type expressions (`TypeExpr`):**
//!   - Primitives/builtins (`nil`, `boolean`, `number`, `string`, `any`, `unknown`, `never`,
//!     `buffer`, `vector`), named/module-qualified types, string/boolean singleton types
//!   - Optional `T?`, union `T | U`, intersection `T & U`, parenthesized `(T)`
//!   - Table types (`{}`, `{ T }`, `{ [K]: V }`, `{ field: T, ... }`)
//!   - Function types (`(a: T, b: U) -> R`, `(T, U) -> (R1, R2)`, `() -> ()`).
//!
//! # Unsupported Constructs (Explicit `UNSUPPORTED_SYNTAX` Diagnostics)
//! - Generic type parameter lists on functions, type aliases, type instantiations, or function
//!   types (`function foo<T>(...)`, `type Box<T> = ...`, `Array<number>`, `<T>(T) -> T`).
//! - `typeof(...)` type annotations.
//! - Variadic type packs (`...number`, `...T`).

use crate::error::{DiagnosticSeverity, ScriptDiagnostic};
use crate::validator::lexer::{Token, TokenKind};

/// Hard recursion guard to prevent stack overflow on pathologically nested inputs.
const MAX_PARSE_DEPTH: usize = 128;

/// Hard bound on chained binary/postfix/cast operators per expression to prevent deep left-leaning
/// ASTs from overflowing the stack during AST traversal or drop.
const MAX_BINARY_CHAIN: usize = 256;

/// Root AST node for a Luau script chunk.
#[derive(Clone, Debug)]
pub(crate) struct Chunk {
    pub(crate) stmts: Vec<Stmt>,
}

/// Output of parsing a Luau token stream.
#[derive(Clone, Debug)]
pub(crate) struct ParseOutput {
    pub(crate) chunk: Chunk,
    pub(crate) diagnostics: Vec<ScriptDiagnostic>,
}

/// A statement tagged with its 1-based starting line number.
#[derive(Clone, Debug)]
pub(crate) struct Stmt {
    pub(crate) line: u32,
    pub(crate) kind: StmtKind,
}

/// Supported statement kinds.
#[derive(Clone, Debug)]
pub(crate) enum StmtKind {
    LocalDecl {
        vars: Vec<TypedName>,
        values: Vec<Expr>,
    },
    LocalFunction {
        name: String,
        func: FuncDef,
    },
    FunctionDecl {
        base: String,
        base_line: u32,
        fields: Vec<String>,
        method: Option<String>,
        func: FuncDef,
    },
    TypeAlias {
        name: String,
        ty: TypeExpr,
    },
    Assign {
        targets: Vec<LValue>,
        values: Vec<Expr>,
    },
    CompoundAssign {
        target: LValue,
        op: CompoundOp,
        value: Expr,
    },
    Call(Expr),
    If {
        cond: Expr,
        then_block: Vec<Stmt>,
        elseifs: Vec<(u32, Expr, Vec<Stmt>)>,
        else_block: Option<Vec<Stmt>>,
    },
    While {
        cond: Expr,
        body: Vec<Stmt>,
    },
    Repeat {
        body: Vec<Stmt>,
        until: Expr,
    },
    NumericFor {
        var: TypedName,
        start: Box<Expr>,
        stop: Box<Expr>,
        step: Option<Box<Expr>>,
        body: Vec<Stmt>,
    },
    GenericFor {
        vars: Vec<TypedName>,
        iterators: Vec<Expr>,
        body: Vec<Stmt>,
    },
    DoBlock(Vec<Stmt>),
    Return(Vec<Expr>),
    Break,
    Continue,
}

/// Variable binding with an optional `--!strict` type annotation.
#[derive(Clone, Debug)]
pub(crate) struct TypedName {
    pub(crate) name: String,
    pub(crate) line: u32,
    pub(crate) ty: Option<TypeExpr>,
}

/// Function definition shared by `local function`, `function`, and anonymous `function(...)`.
#[derive(Clone, Debug)]
pub(crate) struct FuncDef {
    pub(crate) params: Vec<TypedName>,
    pub(crate) has_varargs: bool,
    pub(crate) return_type: Option<ReturnType>,
    pub(crate) body: Vec<Stmt>,
}

/// Function return type annotation (`: T`, `: ()`, or `: (T1, T2)`).
#[derive(Clone, Debug)]
pub(crate) enum ReturnType {
    Single(TypeExpr),
    Tuple(Vec<TypeExpr>),
}

/// Assignment target (`ident`, `expr.field`, or `expr[index]`).
#[derive(Clone, Debug)]
pub(crate) struct LValue {
    pub(crate) line: u32,
    pub(crate) kind: LValueKind,
}

/// Variant of an assignment target.
#[derive(Clone, Debug)]
pub(crate) enum LValueKind {
    Ident(String),
    Field { base: Box<Expr>, field: String },
    Index { base: Box<Expr>, index: Box<Expr> },
}

/// Compound assignment operator.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum CompoundOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
    Concat,
}

/// Expression node tagged with its 1-based starting line number.
#[derive(Clone, Debug)]
pub(crate) struct Expr {
    pub(crate) line: u32,
    pub(crate) kind: ExprKind,
}

/// Supported expression kinds.
#[derive(Clone, Debug)]
pub(crate) enum ExprKind {
    Nil,
    Bool,
    Number,
    StringLit(String),
    Vararg,
    Ident(String),
    Table(Vec<TableField>),
    Function(FuncDef),
    IfExpr {
        cond: Box<Expr>,
        then_expr: Box<Expr>,
        elseifs: Vec<(Expr, Expr)>,
        else_expr: Box<Expr>,
    },
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinaryOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    TypeCast {
        expr: Box<Expr>,
        ty: TypeExpr,
    },
    Field {
        base: Box<Expr>,
        field: String,
    },
    Index {
        base: Box<Expr>,
        index: Box<Expr>,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<Expr>,
    },
    MethodCall {
        base: Box<Expr>,
        method: String,
        args: Vec<Expr>,
    },
}

/// A single entry inside a table constructor `{ ... }`.
#[derive(Clone, Debug)]
pub(crate) enum TableField {
    Named {
        name: String,
        line: u32,
        value: Expr,
    },
    Indexed {
        key: Expr,
        value: Expr,
    },
    Positional(Expr),
}

/// Unary operator.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum UnaryOp {
    Neg,
    Not,
    Len,
}

/// Binary operator.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum BinaryOp {
    Or,
    And,
    Eq,
    Neq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    Concat,
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Pow,
}

/// Supported Luau `--!strict` type expression.
#[derive(Clone, Debug)]
pub(crate) enum TypeExpr {
    Nil,
    Boolean,
    Number,
    String,
    Any,
    Unknown,
    Never,
    Buffer,
    Vector,
    LiteralBool,
    LiteralString,
    Named(String),
    Optional(Box<TypeExpr>),
    Union(Vec<TypeExpr>),
    Intersection(Vec<TypeExpr>),
    Table,
    Function {
        params: Vec<TypeExpr>,
        ret: Box<ReturnType>,
    },
}

/// Parses a lexed token stream into a [`Chunk`] and deterministic diagnostics.
pub(crate) fn parse(file: &str, tokens: &[Token]) -> ParseOutput {
    let mut parser = Parser::new(file, tokens);
    let stmts = parser.parse_block_until(&[TokenKind::Eof]);
    ParseOutput {
        chunk: Chunk { stmts },
        diagnostics: parser.diagnostics,
    }
}

struct Parser<'a> {
    file: &'a str,
    tokens: &'a [Token],
    pos: usize,
    depth: usize,
    diagnostics: Vec<ScriptDiagnostic>,
}

impl<'a> Parser<'a> {
    fn new(file: &'a str, tokens: &'a [Token]) -> Self {
        Self {
            file,
            tokens,
            pos: 0,
            depth: 0,
            diagnostics: Vec::new(),
        }
    }

    fn current(&self) -> &Token {
        self.tokens.get(self.pos).unwrap_or_else(|| {
            self.tokens
                .last()
                .expect("token stream always ends with Eof")
        })
    }

    fn peek(&self) -> &TokenKind {
        &self.current().kind
    }

    fn peek_at(&self, offset: usize) -> &TokenKind {
        self.tokens
            .get(self.pos + offset)
            .map_or(&TokenKind::Eof, |t| &t.kind)
    }

    fn current_line(&self) -> u32 {
        self.current().line
    }

    fn advance(&mut self) -> Token {
        let tok = self.current().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn at(&self, kind: &TokenKind) -> bool {
        self.peek() == kind
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.at(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: &TokenKind, label: &str) -> bool {
        if self.at(expected) {
            self.advance();
            true
        } else {
            let line = self.current_line();
            self.push_syntax_error(line, format!("expected {label}"));
            false
        }
    }

    fn push_syntax_error(&mut self, line: u32, message: impl Into<String>) {
        self.diagnostics.push(ScriptDiagnostic {
            code: "SYNTAX_ERROR".to_owned(),
            severity: DiagnosticSeverity::Error,
            file: self.file.to_owned(),
            line: Some(line),
            message: message.into(),
            hint: None,
        });
    }

    fn push_unsupported(
        &mut self,
        line: u32,
        message: impl Into<String>,
        hint: Option<&'static str>,
    ) {
        self.diagnostics.push(ScriptDiagnostic {
            code: "UNSUPPORTED_SYNTAX".to_owned(),
            severity: DiagnosticSeverity::Error,
            file: self.file.to_owned(),
            line: Some(line),
            message: message.into(),
            hint: hint.map(str::to_owned),
        });
    }

    fn enter_depth(&mut self, line: u32) -> bool {
        if self.depth >= MAX_PARSE_DEPTH {
            self.push_syntax_error(line, "maximum nesting depth exceeded");
            return false;
        }
        self.depth += 1;
        true
    }

    fn exit_depth(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn skip_balanced_angles(&mut self) {
        if !self.at(&TokenKind::Lt) {
            return;
        }
        let mut angle_depth = 0usize;
        while !self.at(&TokenKind::Eof) {
            match self.peek() {
                TokenKind::Lt => {
                    angle_depth += 1;
                    self.advance();
                }
                TokenKind::Gt => {
                    self.advance();
                    angle_depth = angle_depth.saturating_sub(1);
                    if angle_depth == 0 {
                        break;
                    }
                }
                _ => {
                    self.advance();
                }
            }
        }
    }

    fn skip_balanced_parens(&mut self) {
        if !self.at(&TokenKind::LParen) {
            return;
        }
        let mut paren_depth = 0usize;
        while !self.at(&TokenKind::Eof) {
            match self.peek() {
                TokenKind::LParen => {
                    paren_depth += 1;
                    self.advance();
                }
                TokenKind::RParen => {
                    self.advance();
                    paren_depth = paren_depth.saturating_sub(1);
                    if paren_depth == 0 {
                        break;
                    }
                }
                _ => {
                    self.advance();
                }
            }
        }
    }

    fn is_block_terminator(&self, stop_tokens: &[TokenKind]) -> bool {
        matches!(self.peek(), TokenKind::Eof) || stop_tokens.iter().any(|k| k == self.peek())
    }

    fn parse_block_until(&mut self, stop_tokens: &[TokenKind]) -> Vec<Stmt> {
        let mut stmts = Vec::new();
        while !self.is_block_terminator(stop_tokens) {
            if self.eat(&TokenKind::Semicolon) {
                continue;
            }
            let before = self.pos;
            if let Some(stmt) = self.parse_stmt() {
                stmts.push(stmt);
            }
            // Guarantee forward progress on any parse error.
            if self.pos == before && !self.at(&TokenKind::Eof) {
                self.advance();
            }
        }
        stmts
    }

    fn is_type_alias_start(&self) -> bool {
        match self.peek() {
            TokenKind::Ident(s) if s == "export" => {
                matches!(self.peek_at(1), TokenKind::Ident(t) if t == "type")
                    && matches!(self.peek_at(2), TokenKind::Ident(_))
            }
            TokenKind::Ident(s) if s == "type" => {
                matches!(self.peek_at(1), TokenKind::Ident(_))
                    && matches!(self.peek_at(2), TokenKind::Eq | TokenKind::Lt)
            }
            _ => false,
        }
    }

    fn parse_stmt(&mut self) -> Option<Stmt> {
        let line = self.current_line();
        if !self.enter_depth(line) {
            self.advance();
            return None;
        }
        let res = self.parse_stmt_inner(line);
        self.exit_depth();
        res
    }

    fn parse_stmt_inner(&mut self, line: u32) -> Option<Stmt> {
        if self.is_type_alias_start() {
            return self.parse_type_alias_stmt(line);
        }

        match self.peek().clone() {
            TokenKind::Local => self.parse_local_stmt(line),
            TokenKind::Function => self.parse_function_stmt(line),
            TokenKind::If => self.parse_if_stmt(line),
            TokenKind::While => self.parse_while_stmt(line),
            TokenKind::Repeat => self.parse_repeat_stmt(line),
            TokenKind::For => self.parse_for_stmt(line),
            TokenKind::Do => {
                self.advance();
                let body = self.parse_block_until(&[TokenKind::End]);
                self.expect(&TokenKind::End, "'end' to close 'do' block");
                Some(Stmt {
                    line,
                    kind: StmtKind::DoBlock(body),
                })
            }
            TokenKind::Return => self.parse_return_stmt(line),
            TokenKind::Break => {
                self.advance();
                self.eat(&TokenKind::Semicolon);
                Some(Stmt {
                    line,
                    kind: StmtKind::Break,
                })
            }
            TokenKind::Continue => {
                self.advance();
                self.eat(&TokenKind::Semicolon);
                Some(Stmt {
                    line,
                    kind: StmtKind::Continue,
                })
            }
            TokenKind::Ident(_) | TokenKind::LParen => self.parse_expr_or_assign_stmt(line),
            _ => {
                self.push_syntax_error(line, "unexpected token at start of statement");
                self.advance();
                None
            }
        }
    }

    fn parse_type_alias_stmt(&mut self, line: u32) -> Option<Stmt> {
        if matches!(self.peek(), TokenKind::Ident(s) if s == "export") {
            self.advance();
        }
        // Consume contextual `type`
        self.advance();
        let name = match self.advance().kind {
            TokenKind::Ident(n) => n,
            _ => {
                self.push_syntax_error(line, "expected type alias name after 'type'");
                return None;
            }
        };
        if self.at(&TokenKind::Lt) {
            let gen_line = self.current_line();
            self.push_unsupported(
                gen_line,
                format!("generic type parameters on 'type {name}<...>' are not supported in the Tethys --!strict subset"),
                Some("declare concrete non-generic type aliases instead"),
            );
            self.skip_balanced_angles();
        }
        self.expect(&TokenKind::Eq, "'=' in type alias declaration");
        let ty = self.parse_type_expr();
        Some(Stmt {
            line,
            kind: StmtKind::TypeAlias { name, ty },
        })
    }

    fn parse_local_stmt(&mut self, line: u32) -> Option<Stmt> {
        self.advance(); // consume `local`
        if self.eat(&TokenKind::Function) {
            let name_tok = self.advance();
            let name = match name_tok.kind {
                TokenKind::Ident(s) => s,
                _ => {
                    self.push_syntax_error(
                        name_tok.line,
                        "expected function name after 'local function'",
                    );
                    return None;
                }
            };
            if self.at(&TokenKind::Lt) {
                let gen_line = self.current_line();
                self.push_unsupported(
                    gen_line,
                    format!("generic type parameters on 'local function {name}<...>' are not supported in the Tethys --!strict subset"),
                    Some("use concrete parameter and return type annotations instead"),
                );
                self.skip_balanced_angles();
            }
            let func = self.parse_func_def();
            return Some(Stmt {
                line,
                kind: StmtKind::LocalFunction { name, func },
            });
        }

        let mut vars = Vec::new();
        loop {
            let var = self.parse_typed_name()?;
            vars.push(var);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }

        let values = if self.eat(&TokenKind::Eq) {
            self.parse_expr_list()
        } else {
            Vec::new()
        };

        Some(Stmt {
            line,
            kind: StmtKind::LocalDecl { vars, values },
        })
    }

    fn parse_function_stmt(&mut self, line: u32) -> Option<Stmt> {
        self.advance(); // consume `function`
        let base_tok = self.advance();
        let base_line = base_tok.line;
        let base = match base_tok.kind {
            TokenKind::Ident(s) => s,
            _ => {
                self.push_syntax_error(base_line, "expected function name after 'function'");
                return None;
            }
        };

        let mut fields = Vec::new();
        while self.eat(&TokenKind::Dot) {
            let field_tok = self.advance();
            match field_tok.kind {
                TokenKind::Ident(s) => fields.push(s),
                _ => {
                    self.push_syntax_error(field_tok.line, "expected field name after '.'");
                    break;
                }
            }
        }

        let method = if self.eat(&TokenKind::Colon) {
            let method_tok = self.advance();
            match method_tok.kind {
                TokenKind::Ident(s) => Some(s),
                _ => {
                    self.push_syntax_error(method_tok.line, "expected method name after ':'");
                    None
                }
            }
        } else {
            None
        };

        if self.at(&TokenKind::Lt) {
            let gen_line = self.current_line();
            self.push_unsupported(
                gen_line,
                "generic type parameters on function declarations are not supported in the Tethys --!strict subset",
                Some("use concrete parameter and return type annotations instead"),
            );
            self.skip_balanced_angles();
        }

        let func = self.parse_func_def();
        Some(Stmt {
            line,
            kind: StmtKind::FunctionDecl {
                base,
                base_line,
                fields,
                method,
                func,
            },
        })
    }

    fn parse_func_def(&mut self) -> FuncDef {
        self.expect(&TokenKind::LParen, "'(' to start function parameter list");
        let mut params = Vec::new();
        let mut has_varargs = false;

        if !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
            loop {
                if self.eat(&TokenKind::DotDotDot) {
                    has_varargs = true;
                    if self.eat(&TokenKind::Colon) {
                        let _ = self.parse_type_expr();
                    }
                    break;
                }
                if let Some(param) = self.parse_typed_name() {
                    params.push(param);
                } else {
                    break;
                }
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
        }
        self.expect(&TokenKind::RParen, "')' to close function parameter list");

        let return_type = if self.eat(&TokenKind::Colon) {
            Some(self.parse_return_type())
        } else {
            None
        };

        let body = self.parse_block_until(&[TokenKind::End]);
        self.expect(&TokenKind::End, "'end' to close function body");

        FuncDef {
            params,
            has_varargs,
            return_type,
            body,
        }
    }

    fn parse_typed_name(&mut self) -> Option<TypedName> {
        let tok = self.advance();
        let name = match tok.kind {
            TokenKind::Ident(s) => s,
            _ => {
                self.push_syntax_error(tok.line, "expected identifier");
                return None;
            }
        };
        let ty = if self.eat(&TokenKind::Colon) {
            Some(self.parse_type_expr())
        } else {
            None
        };
        Some(TypedName {
            name,
            line: tok.line,
            ty,
        })
    }

    fn parse_if_stmt(&mut self, line: u32) -> Option<Stmt> {
        self.advance(); // `if`
        let cond = self.parse_expr();
        self.expect(&TokenKind::Then, "'then' after 'if' condition");
        let then_block =
            self.parse_block_until(&[TokenKind::ElseIf, TokenKind::Else, TokenKind::End]);

        let mut elseifs = Vec::new();
        while self.at(&TokenKind::ElseIf) {
            let elif_line = self.current_line();
            self.advance();
            let elif_cond = self.parse_expr();
            self.expect(&TokenKind::Then, "'then' after 'elseif' condition");
            let elif_block =
                self.parse_block_until(&[TokenKind::ElseIf, TokenKind::Else, TokenKind::End]);
            elseifs.push((elif_line, elif_cond, elif_block));
        }

        let else_block = if self.eat(&TokenKind::Else) {
            Some(self.parse_block_until(&[TokenKind::End]))
        } else {
            None
        };

        self.expect(&TokenKind::End, "'end' to close 'if' statement");
        Some(Stmt {
            line,
            kind: StmtKind::If {
                cond,
                then_block,
                elseifs,
                else_block,
            },
        })
    }

    fn parse_while_stmt(&mut self, line: u32) -> Option<Stmt> {
        self.advance(); // `while`
        let cond = self.parse_expr();
        self.expect(&TokenKind::Do, "'do' after 'while' condition");
        let body = self.parse_block_until(&[TokenKind::End]);
        self.expect(&TokenKind::End, "'end' to close 'while' loop");
        Some(Stmt {
            line,
            kind: StmtKind::While { cond, body },
        })
    }

    fn parse_repeat_stmt(&mut self, line: u32) -> Option<Stmt> {
        self.advance(); // `repeat`
        let body = self.parse_block_until(&[TokenKind::Until]);
        self.expect(&TokenKind::Until, "'until' to close 'repeat' loop");
        let until = self.parse_expr();
        Some(Stmt {
            line,
            kind: StmtKind::Repeat { body, until },
        })
    }

    fn parse_for_stmt(&mut self, line: u32) -> Option<Stmt> {
        self.advance(); // `for`
        let first_var = self.parse_typed_name()?;

        if self.eat(&TokenKind::Eq) {
            // Numeric for loop
            let start = Box::new(self.parse_expr());
            self.expect(&TokenKind::Comma, "',' in numeric 'for' loop");
            let stop = Box::new(self.parse_expr());
            let step = if self.eat(&TokenKind::Comma) {
                Some(Box::new(self.parse_expr()))
            } else {
                None
            };
            self.expect(&TokenKind::Do, "'do' in numeric 'for' loop");
            let body = self.parse_block_until(&[TokenKind::End]);
            self.expect(&TokenKind::End, "'end' to close numeric 'for' loop");
            Some(Stmt {
                line,
                kind: StmtKind::NumericFor {
                    var: first_var,
                    start,
                    stop,
                    step,
                    body,
                },
            })
        } else {
            // Generic for loop
            let mut vars = vec![first_var];
            while self.eat(&TokenKind::Comma) {
                if let Some(v) = self.parse_typed_name() {
                    vars.push(v);
                } else {
                    break;
                }
            }
            self.expect(&TokenKind::In, "'in' in generic 'for' loop");
            let iterators = self.parse_expr_list();
            self.expect(&TokenKind::Do, "'do' in generic 'for' loop");
            let body = self.parse_block_until(&[TokenKind::End]);
            self.expect(&TokenKind::End, "'end' to close generic 'for' loop");
            Some(Stmt {
                line,
                kind: StmtKind::GenericFor {
                    vars,
                    iterators,
                    body,
                },
            })
        }
    }

    fn parse_return_stmt(&mut self, line: u32) -> Option<Stmt> {
        self.advance(); // `return`
        let values = if matches!(
            self.peek(),
            TokenKind::Eof
                | TokenKind::End
                | TokenKind::Else
                | TokenKind::ElseIf
                | TokenKind::Until
                | TokenKind::Semicolon
        ) {
            Vec::new()
        } else {
            self.parse_expr_list()
        };
        self.eat(&TokenKind::Semicolon);
        Some(Stmt {
            line,
            kind: StmtKind::Return(values),
        })
    }

    fn parse_expr_or_assign_stmt(&mut self, line: u32) -> Option<Stmt> {
        let first = self.parse_prefix_expr();

        // Compound assignment
        if let Some(op) = self.eat_compound_op() {
            let target = self.expr_to_lvalue(first)?;
            let value = self.parse_expr();
            return Some(Stmt {
                line,
                kind: StmtKind::CompoundAssign { target, op, value },
            });
        }

        // Standard assignment (single or multi-target)
        if self.at(&TokenKind::Eq) || self.at(&TokenKind::Comma) {
            let mut targets = Vec::new();
            targets.push(self.expr_to_lvalue(first)?);
            while self.eat(&TokenKind::Comma) {
                let next_expr = self.parse_prefix_expr();
                if let Some(lv) = self.expr_to_lvalue(next_expr) {
                    targets.push(lv);
                }
            }
            self.expect(&TokenKind::Eq, "'=' in assignment statement");
            let values = self.parse_expr_list();
            return Some(Stmt {
                line,
                kind: StmtKind::Assign { targets, values },
            });
        }

        // Otherwise must be a function/method call statement.
        if matches!(
            first.kind,
            ExprKind::Call { .. } | ExprKind::MethodCall { .. }
        ) {
            return Some(Stmt {
                line,
                kind: StmtKind::Call(first),
            });
        }

        self.push_syntax_error(line, "expected assignment or function call statement");
        None
    }

    fn eat_compound_op(&mut self) -> Option<CompoundOp> {
        let op = match self.peek() {
            TokenKind::PlusEq => CompoundOp::Add,
            TokenKind::MinusEq => CompoundOp::Sub,
            TokenKind::StarEq => CompoundOp::Mul,
            TokenKind::SlashEq => CompoundOp::Div,
            TokenKind::SlashSlashEq => CompoundOp::FloorDiv,
            TokenKind::PercentEq => CompoundOp::Mod,
            TokenKind::CaretEq => CompoundOp::Pow,
            TokenKind::DotDotEq => CompoundOp::Concat,
            _ => return None,
        };
        self.advance();
        Some(op)
    }

    fn expr_to_lvalue(&mut self, expr: Expr) -> Option<LValue> {
        let line = expr.line;
        let kind = match expr.kind {
            ExprKind::Ident(name) => LValueKind::Ident(name),
            ExprKind::Field { base, field } => LValueKind::Field { base, field },
            ExprKind::Index { base, index } => LValueKind::Index { base, index },
            _ => {
                self.push_syntax_error(line, "invalid assignment target");
                return None;
            }
        };
        Some(LValue { line, kind })
    }

    fn parse_expr_list(&mut self) -> Vec<Expr> {
        let mut exprs = Vec::new();
        exprs.push(self.parse_expr());
        while self.eat(&TokenKind::Comma) {
            exprs.push(self.parse_expr());
        }
        exprs
    }

    fn parse_expr(&mut self) -> Expr {
        let line = self.current_line();
        if !self.enter_depth(line) {
            return Expr {
                line,
                kind: ExprKind::Nil,
            };
        }
        let mut chain_len = 0usize;
        let expr = self.parse_binary_expr(1, &mut chain_len);
        self.exit_depth();
        expr
    }

    fn parse_binary_expr(&mut self, min_prec: u8, chain_len: &mut usize) -> Expr {
        let mut left = self.parse_unary_expr();

        while let Some((op, left_prec, right_prec)) = peek_binary_op(self.peek()) {
            if left_prec < min_prec {
                break;
            }
            let op_line = self.current_line();
            if *chain_len >= MAX_BINARY_CHAIN {
                self.push_syntax_error(
                    op_line,
                    format!("maximum binary expression chain length ({MAX_BINARY_CHAIN}) exceeded"),
                );
                while let Some((_, lp, _)) = peek_binary_op(self.peek()) {
                    if lp < min_prec {
                        break;
                    }
                    self.advance();
                    let _ = self.parse_unary_expr();
                }
                break;
            }
            if !self.enter_depth(op_line) {
                while let Some((_, lp, _)) = peek_binary_op(self.peek()) {
                    if lp < min_prec {
                        break;
                    }
                    self.advance();
                    let _ = self.parse_unary_expr();
                }
                break;
            }
            *chain_len += 1;
            self.advance();
            let right = self.parse_binary_expr(right_prec, chain_len);
            self.exit_depth();
            left = Expr {
                line: op_line,
                kind: ExprKind::Binary {
                    op,
                    left: Box::new(left),
                    right: Box::new(right),
                },
            };
        }

        left
    }

    fn parse_unary_expr(&mut self) -> Expr {
        let line = self.current_line();
        let unary = match self.peek() {
            TokenKind::Minus => Some(UnaryOp::Neg),
            TokenKind::Not => Some(UnaryOp::Not),
            TokenKind::Hash => Some(UnaryOp::Len),
            _ => None,
        };
        if let Some(op) = unary {
            if !self.enter_depth(line) {
                while matches!(
                    self.peek(),
                    TokenKind::Minus | TokenKind::Not | TokenKind::Hash
                ) {
                    self.advance();
                }
                return Expr {
                    line,
                    kind: ExprKind::Nil,
                };
            }
            self.advance();
            // Unary operators bind tighter than all binary operators except `^` (prec 11).
            let mut chain_len = 0usize;
            let expr = self.parse_binary_expr(10, &mut chain_len);
            self.exit_depth();
            return Expr {
                line,
                kind: ExprKind::Unary {
                    op,
                    expr: Box::new(expr),
                },
            };
        }

        let mut expr = self.parse_simple_expr();
        let mut cast_count = 0usize;
        while self.eat(&TokenKind::ColonColon) {
            let cast_line = expr.line;
            let ty = self.parse_type_expr();
            cast_count += 1;
            if cast_count > MAX_BINARY_CHAIN {
                self.push_syntax_error(
                    cast_line,
                    format!("maximum type cast chain length ({MAX_BINARY_CHAIN}) exceeded"),
                );
                while self.eat(&TokenKind::ColonColon) {
                    let _ = self.parse_type_expr();
                }
                break;
            }
            expr = Expr {
                line: cast_line,
                kind: ExprKind::TypeCast {
                    expr: Box::new(expr),
                    ty,
                },
            };
        }
        expr
    }

    fn parse_simple_expr(&mut self) -> Expr {
        let line = self.current_line();
        match self.peek().clone() {
            TokenKind::Nil => {
                self.advance();
                Expr {
                    line,
                    kind: ExprKind::Nil,
                }
            }
            TokenKind::True | TokenKind::False => {
                self.advance();
                Expr {
                    line,
                    kind: ExprKind::Bool,
                }
            }
            TokenKind::Number(_) => {
                self.advance();
                Expr {
                    line,
                    kind: ExprKind::Number,
                }
            }
            TokenKind::StringLit(s) => {
                self.advance();
                Expr {
                    line,
                    kind: ExprKind::StringLit(s),
                }
            }
            TokenKind::DotDotDot => {
                self.advance();
                Expr {
                    line,
                    kind: ExprKind::Vararg,
                }
            }
            TokenKind::LBrace => self.parse_table_constructor(),
            TokenKind::Function => {
                self.advance();
                if self.at(&TokenKind::Lt) {
                    let gen_line = self.current_line();
                    self.push_unsupported(
                        gen_line,
                        "generic type parameters on anonymous functions are not supported in the Tethys --!strict subset",
                        Some("use concrete parameter and return type annotations instead"),
                    );
                    self.skip_balanced_angles();
                }
                let func = self.parse_func_def();
                Expr {
                    line,
                    kind: ExprKind::Function(func),
                }
            }
            TokenKind::If => self.parse_if_expr(line),
            TokenKind::Ident(_) | TokenKind::LParen => self.parse_prefix_expr(),
            _ => {
                self.push_syntax_error(line, "unexpected token in expression");
                if !self.at(&TokenKind::Eof) {
                    self.advance();
                }
                Expr {
                    line,
                    kind: ExprKind::Nil,
                }
            }
        }
    }

    fn parse_if_expr(&mut self, line: u32) -> Expr {
        self.advance(); // `if`
        let cond = self.parse_expr();
        self.expect(&TokenKind::Then, "'then' in inline 'if' expression");
        let then_expr = self.parse_expr();

        let mut elseifs = Vec::new();
        while self.eat(&TokenKind::ElseIf) {
            let c = self.parse_expr();
            self.expect(&TokenKind::Then, "'then' in inline 'elseif' expression");
            let e = self.parse_expr();
            elseifs.push((c, e));
        }

        self.expect(&TokenKind::Else, "'else' in inline 'if' expression");
        let else_expr = self.parse_expr();

        Expr {
            line,
            kind: ExprKind::IfExpr {
                cond: Box::new(cond),
                then_expr: Box::new(then_expr),
                elseifs,
                else_expr: Box::new(else_expr),
            },
        }
    }

    fn parse_prefix_expr(&mut self) -> Expr {
        let line = self.current_line();
        let mut expr = match self.peek().clone() {
            TokenKind::Ident(name) => {
                self.advance();
                Expr {
                    line,
                    kind: ExprKind::Ident(name),
                }
            }
            TokenKind::LParen => {
                self.advance();
                let inner = self.parse_expr();
                self.expect(&TokenKind::RParen, "')' to close parenthesized expression");
                inner
            }
            _ => {
                self.push_syntax_error(line, "expected identifier or '('");
                return Expr {
                    line,
                    kind: ExprKind::Nil,
                };
            }
        };

        let mut suffix_count = 0usize;
        loop {
            let suffix_line = self.current_line();
            let is_suffix = matches!(
                self.peek(),
                TokenKind::Dot
                    | TokenKind::LBracket
                    | TokenKind::Colon
                    | TokenKind::LParen
                    | TokenKind::LBrace
                    | TokenKind::StringLit(_)
            );
            if !is_suffix {
                break;
            }
            suffix_count += 1;
            if suffix_count > MAX_BINARY_CHAIN {
                self.push_syntax_error(
                    suffix_line,
                    format!(
                        "maximum postfix expression chain length ({MAX_BINARY_CHAIN}) exceeded"
                    ),
                );
                break;
            }
            match self.peek() {
                TokenKind::Dot => {
                    self.advance();
                    let field = match self.advance().kind {
                        TokenKind::Ident(s) => s,
                        TokenKind::Continue => "continue".to_owned(),
                        _ => {
                            self.push_syntax_error(
                                suffix_line,
                                "expected field identifier after '.'",
                            );
                            break;
                        }
                    };
                    expr = Expr {
                        line: suffix_line,
                        kind: ExprKind::Field {
                            base: Box::new(expr),
                            field,
                        },
                    };
                }
                TokenKind::LBracket => {
                    self.advance();
                    let index = self.parse_expr();
                    self.expect(&TokenKind::RBracket, "']' to close index expression");
                    expr = Expr {
                        line: suffix_line,
                        kind: ExprKind::Index {
                            base: Box::new(expr),
                            index: Box::new(index),
                        },
                    };
                }
                TokenKind::Colon => {
                    self.advance();
                    let method = match self.advance().kind {
                        TokenKind::Ident(s) => s,
                        _ => {
                            self.push_syntax_error(
                                suffix_line,
                                "expected method identifier after ':'",
                            );
                            break;
                        }
                    };
                    let args = self.parse_call_args();
                    expr = Expr {
                        line: suffix_line,
                        kind: ExprKind::MethodCall {
                            base: Box::new(expr),
                            method,
                            args,
                        },
                    };
                }
                TokenKind::LParen | TokenKind::LBrace | TokenKind::StringLit(_) => {
                    let args = self.parse_call_args();
                    expr = Expr {
                        line: suffix_line,
                        kind: ExprKind::Call {
                            callee: Box::new(expr),
                            args,
                        },
                    };
                }
                _ => break,
            }
        }

        expr
    }

    fn parse_call_args(&mut self) -> Vec<Expr> {
        match self.peek().clone() {
            TokenKind::LParen => {
                self.advance();
                let mut args = Vec::new();
                if !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
                    args = self.parse_expr_list();
                }
                self.expect(&TokenKind::RParen, "')' to close argument list");
                args
            }
            TokenKind::LBrace => vec![self.parse_table_constructor()],
            TokenKind::StringLit(s) => {
                let line = self.current_line();
                self.advance();
                vec![Expr {
                    line,
                    kind: ExprKind::StringLit(s),
                }]
            }
            _ => {
                let line = self.current_line();
                self.push_syntax_error(line, "expected function call arguments");
                Vec::new()
            }
        }
    }

    fn parse_table_constructor(&mut self) -> Expr {
        let line = self.current_line();
        self.expect(&TokenKind::LBrace, "'{' to start table constructor");
        let mut fields = Vec::new();

        while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
            let field_line = self.current_line();
            if self.eat(&TokenKind::LBracket) {
                let key = self.parse_expr();
                self.expect(&TokenKind::RBracket, "']' in table field key");
                self.expect(&TokenKind::Eq, "'=' after table field key");
                let value = self.parse_expr();
                fields.push(TableField::Indexed { key, value });
            } else if let TokenKind::Ident(name) = self.peek().clone() {
                if self.peek_at(1) == &TokenKind::Eq {
                    self.advance();
                    self.advance();
                    let value = self.parse_expr();
                    fields.push(TableField::Named {
                        name,
                        line: field_line,
                        value,
                    });
                } else {
                    let value = self.parse_expr();
                    fields.push(TableField::Positional(value));
                }
            } else {
                let value = self.parse_expr();
                fields.push(TableField::Positional(value));
            }

            if !self.eat(&TokenKind::Comma) && !self.eat(&TokenKind::Semicolon) {
                break;
            }
        }

        self.expect(&TokenKind::RBrace, "'}' to close table constructor");
        Expr {
            line,
            kind: ExprKind::Table(fields),
        }
    }

    fn parse_return_type(&mut self) -> ReturnType {
        let line = self.current_line();
        if self.at(&TokenKind::DotDotDot) {
            self.push_unsupported(
                line,
                "variadic type packs ('...T') are not supported in the Tethys --!strict subset",
                Some("use explicit fixed return types instead"),
            );
            self.advance();
            let _ = self.parse_type_expr();
            return ReturnType::Single(TypeExpr::Unknown);
        }

        if self.at(&TokenKind::LParen) {
            // Disambiguate `()` / `(T1, T2)` return tuple vs `(a: T) -> R` function return type.
            let saved_pos = self.pos;
            let saved_diag_len = self.diagnostics.len();
            self.advance(); // `(`
            if self.eat(&TokenKind::RParen) {
                if self.at(&TokenKind::Arrow) {
                    // Function return type `() -> R`
                    self.pos = saved_pos;
                    self.diagnostics.truncate(saved_diag_len);
                    return ReturnType::Single(self.parse_type_expr());
                }
                return ReturnType::Tuple(Vec::new());
            }

            // Try parsing as tuple first; if followed by `->` or named param `name: T`, rewind and parse as `TypeExpr`.
            let mut is_func_type = false;
            if matches!(self.peek(), TokenKind::Ident(_)) && self.peek_at(1) == &TokenKind::Colon {
                is_func_type = true;
            }
            if is_func_type {
                self.pos = saved_pos;
                self.diagnostics.truncate(saved_diag_len);
                return ReturnType::Single(self.parse_type_expr());
            }

            let mut elems = Vec::new();
            loop {
                if self.at(&TokenKind::DotDotDot) {
                    let pack_line = self.current_line();
                    self.push_unsupported(
                        pack_line,
                        "variadic type packs ('...T') are not supported in the Tethys --!strict subset",
                        Some("use explicit fixed return types instead"),
                    );
                    self.advance();
                    let _ = self.parse_type_expr();
                } else {
                    elems.push(self.parse_type_expr());
                }
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
            self.expect(&TokenKind::RParen, "')' to close return type tuple");

            if self.at(&TokenKind::Arrow) {
                // Actually a function type `(T1, T2) -> R`!
                self.advance(); // `->`
                let ret = self.parse_return_type();
                return ReturnType::Single(TypeExpr::Function {
                    params: elems,
                    ret: Box::new(ret),
                });
            }

            return if elems.len() == 1 {
                ReturnType::Single(elems.into_iter().next().unwrap_or(TypeExpr::Unknown))
            } else {
                ReturnType::Tuple(elems)
            };
        }

        ReturnType::Single(self.parse_type_expr())
    }

    fn parse_type_expr(&mut self) -> TypeExpr {
        let line = self.current_line();
        if !self.enter_depth(line) {
            return TypeExpr::Unknown;
        }
        let ty = self.parse_union_type();
        self.exit_depth();
        ty
    }

    fn parse_union_type(&mut self) -> TypeExpr {
        // Luau allows a leading `|` in multiline union type definitions.
        self.eat(&TokenKind::Pipe);
        let first = self.parse_intersection_type();
        if !self.at(&TokenKind::Pipe) {
            return first;
        }
        let mut members = vec![first];
        while self.eat(&TokenKind::Pipe) {
            members.push(self.parse_intersection_type());
        }
        TypeExpr::Union(members)
    }

    fn parse_intersection_type(&mut self) -> TypeExpr {
        // Luau allows a leading `&` in multiline intersection type definitions.
        self.eat(&TokenKind::Amp);
        let first = self.parse_postfix_type();
        if !self.at(&TokenKind::Amp) {
            return first;
        }
        let mut members = vec![first];
        while self.eat(&TokenKind::Amp) {
            members.push(self.parse_postfix_type());
        }
        TypeExpr::Intersection(members)
    }

    fn parse_postfix_type(&mut self) -> TypeExpr {
        let mut ty = self.parse_primary_type();
        let mut opt_count = 0usize;
        while self.eat(&TokenKind::Question) {
            opt_count += 1;
            if opt_count > MAX_PARSE_DEPTH {
                self.push_syntax_error(
                    self.current_line(),
                    format!("maximum optional type nesting ({MAX_PARSE_DEPTH}) exceeded"),
                );
                while self.eat(&TokenKind::Question) {}
                break;
            }
            ty = TypeExpr::Optional(Box::new(ty));
        }
        ty
    }

    fn parse_primary_type(&mut self) -> TypeExpr {
        let line = self.current_line();
        match self.peek().clone() {
            TokenKind::DotDotDot => {
                self.push_unsupported(
                    line,
                    "variadic type packs ('...T') are not supported in the Tethys --!strict subset",
                    Some("use explicit parameter/return types instead"),
                );
                self.advance();
                if matches!(
                    self.peek(),
                    TokenKind::Ident(_) | TokenKind::Nil | TokenKind::LParen | TokenKind::LBrace
                ) {
                    let _ = self.parse_postfix_type();
                }
                TypeExpr::Unknown
            }
            TokenKind::Lt => {
                self.push_unsupported(
                    line,
                    "generic function types ('<T>(...) -> ...') are not supported in the Tethys --!strict subset",
                    Some("use concrete non-generic function types instead"),
                );
                self.skip_balanced_angles();
                if self.at(&TokenKind::LParen) {
                    self.parse_paren_or_func_type(line)
                } else {
                    TypeExpr::Unknown
                }
            }
            TokenKind::Nil => {
                self.advance();
                TypeExpr::Nil
            }
            TokenKind::True | TokenKind::False => {
                self.advance();
                TypeExpr::LiteralBool
            }
            TokenKind::StringLit(_) => {
                self.advance();
                TypeExpr::LiteralString
            }
            TokenKind::LBrace => self.parse_table_type(),
            TokenKind::LParen => self.parse_paren_or_func_type(line),
            TokenKind::Ident(name) => {
                if name == "typeof" && self.peek_at(1) == &TokenKind::LParen {
                    self.advance();
                    self.push_unsupported(
                        line,
                        "'typeof(...)' type annotations are not supported in the Tethys --!strict subset",
                        Some("write an explicit named or structural type annotation instead"),
                    );
                    self.skip_balanced_parens();
                    return TypeExpr::Unknown;
                }
                self.advance();

                let mut full_name = name;
                while self.eat(&TokenKind::Dot) {
                    if let TokenKind::Ident(part) = self.peek().clone() {
                        self.advance();
                        full_name.push('.');
                        full_name.push_str(&part);
                    } else {
                        self.push_syntax_error(self.current_line(), "expected type name after '.'");
                        break;
                    }
                }

                if self.at(&TokenKind::Lt) {
                    let gen_line = self.current_line();
                    self.push_unsupported(
                        gen_line,
                        format!("generic type arguments on '{full_name}<...>' are not supported in the Tethys --!strict subset"),
                        Some("use concrete non-generic types instead"),
                    );
                    self.skip_balanced_angles();
                }

                match full_name.as_str() {
                    "boolean" => TypeExpr::Boolean,
                    "number" => TypeExpr::Number,
                    "string" => TypeExpr::String,
                    "any" => TypeExpr::Any,
                    "unknown" => TypeExpr::Unknown,
                    "never" => TypeExpr::Never,
                    "buffer" => TypeExpr::Buffer,
                    "vector" => TypeExpr::Vector,
                    _ => TypeExpr::Named(full_name),
                }
            }
            _ => {
                self.push_syntax_error(line, "expected type expression");
                if !self.at(&TokenKind::Eof) {
                    self.advance();
                }
                TypeExpr::Unknown
            }
        }
    }

    fn parse_table_type(&mut self) -> TypeExpr {
        self.expect(&TokenKind::LBrace, "'{' to start table type");

        if !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
            // Check for array table type `{ T }` (only if not `[K]: V` and not `name: T` and not `read/write name: T`).
            let is_indexer = self.at(&TokenKind::LBracket);
            let is_named_field =
                matches!(self.peek(), TokenKind::Ident(_)) && self.peek_at(1) == &TokenKind::Colon;
            let is_access_field = matches!(self.peek(), TokenKind::Ident(s) if s == "read" || s == "write")
                && matches!(self.peek_at(1), TokenKind::Ident(_))
                && self.peek_at(2) == &TokenKind::Colon;

            if !is_indexer && !is_named_field && !is_access_field {
                let _ = self.parse_type_expr();
            } else {
                while !self.at(&TokenKind::RBrace) && !self.at(&TokenKind::Eof) {
                    if self.eat(&TokenKind::LBracket) {
                        let _ = self.parse_type_expr();
                        self.expect(&TokenKind::RBracket, "']' in table indexer type");
                        self.expect(&TokenKind::Colon, "':' in table indexer type");
                        let _ = self.parse_type_expr();
                    } else {
                        // Optional `read` / `write` property access modifier
                        if matches!(self.peek(), TokenKind::Ident(s) if s == "read" || s == "write")
                            && matches!(self.peek_at(1), TokenKind::Ident(_))
                            && self.peek_at(2) == &TokenKind::Colon
                        {
                            self.advance();
                        }
                        if matches!(self.peek(), TokenKind::Ident(_)) {
                            self.advance();
                            self.expect(&TokenKind::Colon, "':' after table field name in type");
                            let _ = self.parse_type_expr();
                        } else {
                            self.push_syntax_error(
                                self.current_line(),
                                "expected field name or '[Key]: Value' in table type",
                            );
                            self.advance();
                        }
                    }

                    if !self.eat(&TokenKind::Comma) && !self.eat(&TokenKind::Semicolon) {
                        break;
                    }
                }
            }
        }

        self.expect(&TokenKind::RBrace, "'}' to close table type");
        TypeExpr::Table
    }

    fn parse_paren_or_func_type(&mut self, line: u32) -> TypeExpr {
        self.expect(&TokenKind::LParen, "'(' in type expression");
        let mut params = Vec::new();
        let mut had_named = false;

        if !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Eof) {
            loop {
                if self.at(&TokenKind::DotDotDot) {
                    let pack_line = self.current_line();
                    self.push_unsupported(
                        pack_line,
                        "variadic type packs ('...T') are not supported in the Tethys --!strict subset",
                        Some("use explicit parameter types instead"),
                    );
                    self.advance();
                    if !self.at(&TokenKind::RParen) && !self.at(&TokenKind::Comma) {
                        let _ = self.parse_type_expr();
                    }
                } else if matches!(self.peek(), TokenKind::Ident(_))
                    && self.peek_at(1) == &TokenKind::Colon
                {
                    had_named = true;
                    self.advance(); // param name
                    self.advance(); // `:`
                    params.push(self.parse_type_expr());
                } else {
                    params.push(self.parse_type_expr());
                }

                if !self.eat(&TokenKind::Comma) {
                    break;
                }
            }
        }

        self.expect(&TokenKind::RParen, "')' in type expression");

        if self.eat(&TokenKind::Arrow) {
            let ret = self.parse_return_type();
            return TypeExpr::Function {
                params,
                ret: Box::new(ret),
            };
        }

        if params.len() == 1 && !had_named {
            return params.into_iter().next().unwrap_or(TypeExpr::Unknown);
        }

        self.push_syntax_error(line, "expected '->' after function type parameter list");
        TypeExpr::Unknown
    }
}

/// Returns `(BinaryOp, left_binding_power, right_binding_power)` following standard Lua/Luau precedence.
fn peek_binary_op(kind: &TokenKind) -> Option<(BinaryOp, u8, u8)> {
    match kind {
        TokenKind::Or => Some((BinaryOp::Or, 1, 2)),
        TokenKind::And => Some((BinaryOp::And, 3, 4)),
        TokenKind::EqEq => Some((BinaryOp::Eq, 5, 6)),
        TokenKind::TildeEq => Some((BinaryOp::Neq, 5, 6)),
        TokenKind::Lt => Some((BinaryOp::Lt, 5, 6)),
        TokenKind::LtEq => Some((BinaryOp::LtEq, 5, 6)),
        TokenKind::Gt => Some((BinaryOp::Gt, 5, 6)),
        TokenKind::GtEq => Some((BinaryOp::GtEq, 5, 6)),
        // `..` is right-associative
        TokenKind::DotDot => Some((BinaryOp::Concat, 7, 7)),
        TokenKind::Plus => Some((BinaryOp::Add, 8, 9)),
        TokenKind::Minus => Some((BinaryOp::Sub, 8, 9)),
        TokenKind::Star => Some((BinaryOp::Mul, 9, 10)),
        TokenKind::Slash => Some((BinaryOp::Div, 9, 10)),
        TokenKind::SlashSlash => Some((BinaryOp::FloorDiv, 9, 10)),
        TokenKind::Percent => Some((BinaryOp::Mod, 9, 10)),
        // `^` is right-associative and binds tighter than unary ops (prec 10)
        TokenKind::Caret => Some((BinaryOp::Pow, 12, 11)),
        _ => None,
    }
}
