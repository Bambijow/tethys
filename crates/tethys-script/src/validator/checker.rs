//! Hardened stateless purity, sandbox disallowlist, `--!strict` type/arity, and
//! [`ComponentCatalog`] checker for parsed Luau ASTs.

use std::collections::{BTreeMap, BTreeSet, btree_map};

use crate::error::{DiagnosticSeverity, ScriptDiagnostic};
use crate::schema::ComponentCatalog;
use crate::validator::parser::{
    BinaryOp, Chunk, CompoundOp, Expr, ExprKind, FuncDef, LValue, LValueKind, ReturnType, Stmt,
    StmtKind, TableField, TypeExpr, UnaryOp,
};

/// Top-level globals forbidden for both read and write access to guarantee sandboxed determinism.
const FORBIDDEN_GLOBALS: &[&str] = &[
    "os",
    "io",
    "debug",
    "coroutine",
    "setmetatable",
    "getmetatable",
    "rawequal",
    "rawset",
    "rawget",
    "collectgarbage",
    "dofile",
    "loadfile",
    "loadstring",
    "require",
    "getfenv",
    "setfenv",
    "_G",
    "_ENV",
    "newproxy",
    "tick",
    "wait",
    "delay",
    "spawn",
];

/// Deterministic standard library globals permitted for read access.
const ALLOWED_GLOBALS: &[&str] = &[
    "math", "table", "string", "bit32", "buffer", "vector", "utf8", "tonumber", "tostring", "type",
    "typeof", "pairs", "ipairs", "next", "select", "unpack", "pcall", "xpcall", "error", "assert",
    "tethys",
];

/// Mutating functions on the Luau `table` library (`arg 0` is mutated, except 5-arg `table.move`
/// where `arg 4` is mutated).
const TABLE_MUTATORS: &[&str] = &["insert", "remove", "clear", "sort", "move"];

/// Mutating functions on the Luau `buffer` library (`arg 0` is mutated).
const BUFFER_MUTATORS: &[&str] = &[
    "writei8",
    "writeu8",
    "writei16",
    "writeu16",
    "writei32",
    "writeu32",
    "writef32",
    "writef64",
    "writestring",
    "writebits",
    "fill",
    "copy",
];

/// Output produced by [`check_chunk`].
#[derive(Clone, Debug)]
pub(crate) struct CheckOutput {
    pub(crate) diagnostics: Vec<ScriptDiagnostic>,
    pub(crate) queried_components: BTreeSet<String>,
    pub(crate) exported_functions: BTreeSet<String>,
}

/// Runs purity, sandbox, type/arity, and component catalog checks over a parsed [`Chunk`].
pub(crate) fn check_chunk(
    file: &str,
    chunk: &Chunk,
    catalog: Option<&ComponentCatalog>,
) -> CheckOutput {
    let mut checker = Checker::new(file, catalog);
    checker.check_chunk(chunk);
    CheckOutput {
        diagnostics: checker.diagnostics,
        queried_components: checker.queried_components,
        exported_functions: checker.exported_functions,
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum ModuleBindingKind {
    Function,
    ImmutableScalar,
    FrozenTable,
    MutableTable,
    MutableBuffer,
    ExportTableCandidate,
    DynamicValue,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum InferredType {
    Nil,
    Boolean,
    Number,
    String,
    Buffer,
    Vector,
    Table,
    Function(Option<Box<FuncSig>>),
    Named(String),
    Union(Vec<InferredType>),
    Unknown,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct FuncSig {
    params: Vec<InferredType>,
    has_varargs: bool,
    ret: Option<InferredReturn>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum InferredReturn {
    Single(InferredType),
    Tuple(Vec<InferredType>),
}

#[derive(Clone, Debug)]
struct ExportFieldInfo {
    is_func: bool,
    sig: Option<FuncSig>,
}

#[derive(Clone, Debug)]
struct Binding {
    name: String,
    decl_line: u32,
    is_module_scope: bool,
    module_kind: Option<ModuleBindingKind>,
    ty: InferredType,
    annotated_ty: Option<InferredType>,
    global_alias: Option<String>,
    member_alias: Option<(String, String)>,
    module_alias: Option<usize>,
    export_fields: BTreeMap<String, ExportFieldInfo>,
    string_list: Option<Vec<(String, u32)>>,
}

struct Scope {
    vars: BTreeMap<String, usize>,
}

struct Checker<'a> {
    file: &'a str,
    catalog: Option<&'a ComponentCatalog>,
    bindings: Vec<Binding>,
    scopes: Vec<Scope>,
    type_aliases: BTreeMap<String, TypeExpr>,
    function_depth: usize,
    return_type_stack: Vec<Option<InferredReturn>>,
    exported_table_binding: Option<usize>,
    queried_components: BTreeSet<String>,
    exported_functions: BTreeSet<String>,
    diagnostics: Vec<ScriptDiagnostic>,
}

impl<'a> Checker<'a> {
    fn new(file: &'a str, catalog: Option<&'a ComponentCatalog>) -> Self {
        Self {
            file,
            catalog,
            bindings: Vec::new(),
            scopes: vec![Scope {
                vars: BTreeMap::new(),
            }],
            type_aliases: BTreeMap::new(),
            function_depth: 0,
            return_type_stack: Vec::new(),
            exported_table_binding: None,
            queried_components: BTreeSet::new(),
            exported_functions: BTreeSet::new(),
            diagnostics: Vec::new(),
        }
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

    fn push_scope(&mut self) {
        self.scopes.push(Scope {
            vars: BTreeMap::new(),
        });
    }

    fn pop_scope(&mut self) {
        if self.scopes.len() > 1 {
            self.scopes.pop();
        }
    }

    fn declare_binding(&mut self, binding: Binding) -> usize {
        let id = self.bindings.len();
        let name = binding.name.clone();
        self.bindings.push(binding);
        if let Some(scope) = self.scopes.last_mut() {
            scope.vars.insert(name, id);
        }
        id
    }

    fn resolve_local(&self, name: &str) -> Option<usize> {
        for scope in self.scopes.iter().rev() {
            if let Some(&id) = scope.vars.get(name) {
                return Some(id);
            }
        }
        None
    }

    fn check_chunk(&mut self, chunk: &Chunk) {
        // Pre-collect top-level type aliases so forward references within the module resolve.
        for stmt in &chunk.stmts {
            if let StmtKind::TypeAlias { name, ty, .. } = &stmt.kind {
                self.type_aliases.insert(name.clone(), ty.clone());
            }
        }

        self.check_block(&chunk.stmts);

        // Finalize module-level export table candidates: any unfrozen module table that was NOT
        // returned as the module export table is forbidden mutable module state.
        let exported_id = self.exported_table_binding;
        let mut unexported_tables = Vec::new();
        for (id, binding) in self.bindings.iter().enumerate() {
            if binding.is_module_scope
                && binding.module_kind == Some(ModuleBindingKind::ExportTableCandidate)
            {
                if Some(id) == exported_id {
                    for (fname, finfo) in &binding.export_fields {
                        if finfo.is_func {
                            self.exported_functions.insert(fname.clone());
                        }
                    }
                } else {
                    unexported_tables.push((binding.name.clone(), binding.decl_line));
                }
            }
        }

        for (name, line) in unexported_tables {
            self.push_diag(
                "MUTABLE_MODULE_STATE",
                line,
                format!(
                    "unfrozen module-level table '{name}' is forbidden mutable module state"
                ),
                Some(
                    "wrap constant module tables in table.freeze(...) or move mutable state into ECS components / function-local variables",
                ),
            );
        }
    }

    fn check_block(&mut self, stmts: &[Stmt]) {
        for stmt in stmts {
            self.check_stmt(stmt);
        }
    }

    fn check_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::TypeAlias { name, ty, .. } => {
                self.type_aliases.insert(name.clone(), ty.clone());
            }
            StmtKind::LocalDecl { vars, values } => {
                self.check_local_decl(stmt.line, vars, values);
            }
            StmtKind::LocalFunction { name, func } => {
                self.check_local_function(stmt.line, name, func);
            }
            StmtKind::FunctionDecl {
                base,
                base_line,
                fields,
                method,
                func,
            } => {
                self.check_function_decl(
                    stmt.line,
                    base,
                    *base_line,
                    fields,
                    method.as_deref(),
                    func,
                );
            }
            StmtKind::Assign { targets, values } => {
                self.check_assign(stmt.line, targets, values);
            }
            StmtKind::CompoundAssign { target, op, value } => {
                self.check_compound_assign(stmt.line, target, *op, value);
            }
            StmtKind::Call(expr) => {
                let _ = self.check_expr(expr);
            }
            StmtKind::If {
                cond,
                then_block,
                elseifs,
                else_block,
            } => {
                let _ = self.check_expr(cond);
                self.push_scope();
                self.check_block(then_block);
                self.pop_scope();
                for (_, c, blk) in elseifs {
                    let _ = self.check_expr(c);
                    self.push_scope();
                    self.check_block(blk);
                    self.pop_scope();
                }
                if let Some(blk) = else_block {
                    self.push_scope();
                    self.check_block(blk);
                    self.pop_scope();
                }
            }
            StmtKind::While { cond, body } => {
                let _ = self.check_expr(cond);
                self.push_scope();
                self.check_block(body);
                self.pop_scope();
            }
            StmtKind::Repeat { body, until } => {
                self.push_scope();
                self.check_block(body);
                let _ = self.check_expr(until);
                self.pop_scope();
            }
            StmtKind::NumericFor {
                var,
                start,
                stop,
                step,
                body,
            } => {
                let start_ty = self.check_expr(start);
                if !is_assignable(&start_ty, &InferredType::Number) {
                    self.push_diag(
                        "TYPE_MISMATCH",
                        start.line,
                        format!(
                            "numeric 'for' start expression has type {}, expected number",
                            start_ty.display_name()
                        ),
                        None,
                    );
                }
                let stop_ty = self.check_expr(stop);
                if !is_assignable(&stop_ty, &InferredType::Number) {
                    self.push_diag(
                        "TYPE_MISMATCH",
                        stop.line,
                        format!(
                            "numeric 'for' stop expression has type {}, expected number",
                            stop_ty.display_name()
                        ),
                        None,
                    );
                }
                if let Some(step_expr) = step {
                    let step_ty = self.check_expr(step_expr);
                    if !is_assignable(&step_ty, &InferredType::Number) {
                        self.push_diag(
                            "TYPE_MISMATCH",
                            step_expr.line,
                            format!(
                                "numeric 'for' step expression has type {}, expected number",
                                step_ty.display_name()
                            ),
                            None,
                        );
                    }
                }
                let annotated = var.ty.as_ref().map(|t| self.resolve_type_expr(t));
                if let Some(ref ann) = annotated {
                    if !is_assignable(&InferredType::Number, ann) {
                        self.push_diag(
                            "TYPE_MISMATCH",
                            var.line,
                            format!(
                                "numeric 'for' variable '{}' annotated as {}, expected number",
                                var.name,
                                ann.display_name()
                            ),
                            None,
                        );
                    }
                }
                self.push_scope();
                self.declare_binding(Binding {
                    name: var.name.clone(),
                    decl_line: var.line,
                    is_module_scope: self.function_depth == 0,
                    module_kind: (self.function_depth == 0)
                        .then_some(ModuleBindingKind::ImmutableScalar),
                    ty: annotated.clone().unwrap_or(InferredType::Number),
                    annotated_ty: annotated,
                    global_alias: None,
                    member_alias: None,
                    module_alias: None,
                    export_fields: BTreeMap::new(),
                    string_list: None,
                });
                self.check_block(body);
                self.pop_scope();
            }
            StmtKind::GenericFor {
                vars,
                iterators,
                body,
            } => {
                for iter in iterators {
                    let _ = self.check_expr(iter);
                }
                self.push_scope();
                for var in vars {
                    let annotated = var.ty.as_ref().map(|t| self.resolve_type_expr(t));
                    self.declare_binding(Binding {
                        name: var.name.clone(),
                        decl_line: var.line,
                        is_module_scope: self.function_depth == 0,
                        module_kind: (self.function_depth == 0)
                            .then_some(ModuleBindingKind::DynamicValue),
                        ty: annotated.clone().unwrap_or(InferredType::Unknown),
                        annotated_ty: annotated,
                        global_alias: None,
                        member_alias: None,
                        module_alias: None,
                        export_fields: BTreeMap::new(),
                        string_list: None,
                    });
                }
                self.check_block(body);
                self.pop_scope();
            }
            StmtKind::DoBlock(body) => {
                self.push_scope();
                self.check_block(body);
                self.pop_scope();
            }
            StmtKind::Return(values) => {
                self.check_return(stmt.line, values);
            }
            StmtKind::Break | StmtKind::Continue => {}
        }
    }

    fn check_local_decl(
        &mut self,
        _stmt_line: u32,
        vars: &[crate::validator::parser::TypedName],
        values: &[Expr],
    ) {
        let is_module = self.function_depth == 0;

        // Evaluate all RHS expressions BEFORE binding new names (Lua semantics).
        let mut evaluated_types = Vec::with_capacity(values.len());
        let mut last_call_tuple: Option<Vec<InferredType>> = None;
        for (idx, expr) in values.iter().enumerate() {
            let ty = self.check_expr(expr);
            if idx + 1 == values.len() {
                last_call_tuple = self.infer_call_return_tuple(expr);
            }
            evaluated_types.push(ty);
        }

        for (idx, var) in vars.iter().enumerate() {
            let annotated = var.ty.as_ref().map(|t| self.resolve_type_expr(t));
            let init_expr = values.get(idx);
            let inferred = if let Some(ty) = evaluated_types.get(idx) {
                ty.clone()
            } else if let Some(ref tuple) = last_call_tuple {
                let offset = idx - (values.len().saturating_sub(1));
                tuple.get(offset).cloned().unwrap_or(InferredType::Unknown)
            } else if values.is_empty() {
                InferredType::Unknown
            } else {
                InferredType::Nil
            };

            if let (Some(ann), Some(expr)) = (&annotated, init_expr) {
                if !is_assignable(&inferred, ann) {
                    self.push_diag(
                        "TYPE_MISMATCH",
                        expr.line,
                        format!(
                            "local '{}' declared as {}, but initialized with {}",
                            var.name,
                            ann.display_name(),
                            inferred.display_name()
                        ),
                        None,
                    );
                }
            }

            let global_alias = init_expr.and_then(|e| self.resolve_global_alias(e));
            let member_alias = init_expr.and_then(|e| self.resolve_member_alias(e));
            let module_alias = if !is_module {
                init_expr.and_then(|e| self.resolve_module_root_binding(e))
            } else {
                None
            };
            let string_list = init_expr.and_then(|e| self.extract_static_string_list(e));

            let mut module_kind = None;
            let mut export_fields = BTreeMap::new();

            if is_module {
                let kind = match init_expr {
                    None => ModuleBindingKind::ImmutableScalar,
                    Some(expr) => self.classify_module_initializer(
                        &var.name,
                        var.line,
                        expr,
                        &inferred,
                        &mut export_fields,
                    ),
                };
                module_kind = Some(kind);
            }

            let effective_ty = annotated.clone().unwrap_or(inferred);
            self.declare_binding(Binding {
                name: var.name.clone(),
                decl_line: var.line,
                is_module_scope: is_module,
                module_kind,
                ty: effective_ty,
                annotated_ty: annotated,
                global_alias,
                member_alias,
                module_alias,
                export_fields,
                string_list,
            });
        }
    }

    fn classify_module_initializer(
        &mut self,
        var_name: &str,
        decl_line: u32,
        expr: &Expr,
        inferred: &InferredType,
        export_fields: &mut BTreeMap<String, ExportFieldInfo>,
    ) -> ModuleBindingKind {
        match &expr.kind {
            ExprKind::Function(func) => {
                let _ = func;
                ModuleBindingKind::Function
            }
            ExprKind::Nil | ExprKind::Bool | ExprKind::Number | ExprKind::StringLit(_) => {
                ModuleBindingKind::ImmutableScalar
            }
            ExprKind::Table(fields) => {
                let mut all_immutable_or_func = true;
                for field in fields {
                    match field {
                        TableField::Named { name, line, value } => {
                            let val_is_func = self.is_function_expr(value);
                            if val_is_func {
                                let sig = self.extract_func_sig_from_expr(value);
                                export_fields
                                    .insert(name.clone(), ExportFieldInfo { is_func: true, sig });
                            } else if !self.is_deeply_immutable_module_value(value) {
                                all_immutable_or_func = false;
                                self.push_diag(
                                    "MUTABLE_MODULE_STATE",
                                    *line,
                                    format!(
                                        "module-level table '{var_name}.{name}' contains unfrozen mutable state"
                                    ),
                                    Some("wrap nested constant tables in table.freeze(...)"),
                                );
                            } else {
                                export_fields.insert(
                                    name.clone(),
                                    ExportFieldInfo {
                                        is_func: false,
                                        sig: None,
                                    },
                                );
                            }
                        }
                        TableField::Indexed { value, .. } | TableField::Positional(value) => {
                            if !self.is_function_expr(value)
                                && !self.is_deeply_immutable_module_value(value)
                            {
                                all_immutable_or_func = false;
                                self.push_diag(
                                    "MUTABLE_MODULE_STATE",
                                    value.line,
                                    format!(
                                        "module-level table '{var_name}' contains unfrozen nested mutable state"
                                    ),
                                    Some("wrap constant tables in table.freeze(...)"),
                                );
                            }
                        }
                    }
                }
                if all_immutable_or_func && self.scopes.len() == 1 {
                    ModuleBindingKind::ExportTableCandidate
                } else {
                    if self.scopes.len() > 1 {
                        self.push_diag(
                            "MUTABLE_MODULE_STATE",
                            decl_line,
                            format!(
                                "unfrozen module-level table '{var_name}' is forbidden mutable module state"
                            ),
                            Some("wrap constant tables in table.freeze(...)"),
                        );
                    }
                    ModuleBindingKind::MutableTable
                }
            }
            ExprKind::Call { callee, args } => {
                if let Some((lib, member)) = self.resolve_stdlib_call(callee) {
                    if lib == "table" && member == "freeze" {
                        if let Some(arg0) = args.first() {
                            self.verify_frozen_table_contents(var_name, arg0);
                        }
                        return ModuleBindingKind::FrozenTable;
                    }
                    if lib == "buffer" && (member == "create" || member == "fromstring") {
                        self.push_diag(
                            "MUTABLE_MODULE_STATE",
                            expr.line,
                            format!(
                                "module-level mutable buffer '{var_name}' created via buffer.{member} is forbidden"
                            ),
                            Some(
                                "allocate buffers inside function scope or store state in ECS components",
                            ),
                        );
                        return ModuleBindingKind::MutableBuffer;
                    }
                    if lib == "table" && (member == "create" || member == "clone") {
                        self.push_diag(
                            "MUTABLE_MODULE_STATE",
                            expr.line,
                            format!(
                                "unfrozen module-level table '{var_name}' created via table.{member} is forbidden"
                            ),
                            Some("wrap constant tables in table.freeze(...)"),
                        );
                        return ModuleBindingKind::MutableTable;
                    }
                    if matches!(
                        lib.as_str(),
                        "math" | "string" | "bit32" | "vector" | "utf8"
                    ) {
                        return ModuleBindingKind::ImmutableScalar;
                    }
                }
                match inferred {
                    InferredType::Buffer => {
                        self.push_diag(
                            "MUTABLE_MODULE_STATE",
                            expr.line,
                            format!("module-level mutable buffer '{var_name}' is forbidden"),
                            Some("allocate buffers inside function scope instead"),
                        );
                        ModuleBindingKind::MutableBuffer
                    }
                    InferredType::Table => {
                        self.push_diag(
                            "MUTABLE_MODULE_STATE",
                            expr.line,
                            format!(
                                "unfrozen module-level table '{var_name}' returned by call is forbidden"
                            ),
                            Some("wrap constant tables in table.freeze(...)"),
                        );
                        ModuleBindingKind::MutableTable
                    }
                    InferredType::Number
                    | InferredType::String
                    | InferredType::Boolean
                    | InferredType::Nil
                    | InferredType::Vector => ModuleBindingKind::ImmutableScalar,
                    InferredType::Function(_) => ModuleBindingKind::Function,
                    _ => ModuleBindingKind::DynamicValue,
                }
            }
            ExprKind::Ident(ident) => {
                if let Some(id) = self.resolve_local(ident) {
                    if let Some(kind) = self.bindings[id].module_kind {
                        return match kind {
                            ModuleBindingKind::MutableBuffer => {
                                self.push_diag(
                                    "MUTABLE_MODULE_STATE",
                                    decl_line,
                                    format!(
                                        "module-level alias '{var_name}' to mutable buffer '{ident}' is forbidden"
                                    ),
                                    None,
                                );
                                ModuleBindingKind::MutableBuffer
                            }
                            ModuleBindingKind::ExportTableCandidate
                            | ModuleBindingKind::MutableTable => {
                                self.push_diag(
                                    "MUTABLE_MODULE_STATE",
                                    decl_line,
                                    format!(
                                        "module-level alias '{var_name}' to unfrozen table '{ident}' is forbidden"
                                    ),
                                    Some("wrap constant tables in table.freeze(...)"),
                                );
                                ModuleBindingKind::MutableTable
                            }
                            other => other,
                        };
                    }
                }
                ModuleBindingKind::ImmutableScalar
            }
            _ => match inferred {
                InferredType::Buffer => {
                    self.push_diag(
                        "MUTABLE_MODULE_STATE",
                        decl_line,
                        format!("module-level mutable buffer '{var_name}' is forbidden"),
                        None,
                    );
                    ModuleBindingKind::MutableBuffer
                }
                InferredType::Number
                | InferredType::String
                | InferredType::Boolean
                | InferredType::Nil
                | InferredType::Vector => ModuleBindingKind::ImmutableScalar,
                InferredType::Function(_) => ModuleBindingKind::Function,
                _ => ModuleBindingKind::DynamicValue,
            },
        }
    }

    fn verify_frozen_table_contents(&mut self, label: &str, expr: &Expr) {
        match &expr.kind {
            ExprKind::Table(fields) => {
                for field in fields {
                    let val = match field {
                        TableField::Named { value, .. }
                        | TableField::Indexed { value, .. }
                        | TableField::Positional(value) => value,
                    };
                    if !self.is_function_expr(val) && !self.is_deeply_immutable_module_value(val) {
                        self.push_diag(
                            "MUTABLE_MODULE_STATE",
                            val.line,
                            format!(
                                "table.freeze(...) is shallow; nested value in '{label}' is unfrozen or mutable"
                            ),
                            Some("wrap nested constant tables in table.freeze(...) and avoid buffers at module scope"),
                        );
                    }
                }
            }
            ExprKind::Call { callee, args } => {
                if let Some((lib, member)) = self.resolve_stdlib_call(callee) {
                    if lib == "table" && member == "freeze" {
                        if let Some(inner) = args.first() {
                            self.verify_frozen_table_contents(label, inner);
                        }
                    } else if lib == "table" && member == "create" {
                        if let Some(fill_val) = args.get(1) {
                            if !self.is_deeply_immutable_module_value(fill_val) {
                                self.push_diag(
                                    "MUTABLE_MODULE_STATE",
                                    fill_val.line,
                                    format!(
                                        "table.freeze(table.create(...)) in '{label}' contains mutable fill value"
                                    ),
                                    None,
                                );
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn is_function_expr(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Function(_) => true,
            ExprKind::Ident(name) => self.resolve_local(name).is_some_and(|id| {
                matches!(self.bindings[id].ty, InferredType::Function(_))
                    || self.bindings[id].module_kind == Some(ModuleBindingKind::Function)
            }),
            ExprKind::TypeCast { expr, .. } => self.is_function_expr(expr),
            _ => false,
        }
    }

    fn extract_func_sig_from_expr(&self, expr: &Expr) -> Option<FuncSig> {
        match &expr.kind {
            ExprKind::Function(func) => Some(self.build_func_sig(func)),
            ExprKind::Ident(name) => self.resolve_local(name).and_then(|id| {
                if let InferredType::Function(Some(sig)) = &self.bindings[id].ty {
                    Some((**sig).clone())
                } else {
                    None
                }
            }),
            _ => None,
        }
    }

    fn is_deeply_immutable_module_value(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Nil | ExprKind::Bool | ExprKind::Number | ExprKind::StringLit(_) => true,
            ExprKind::Function(_) => true,
            ExprKind::Unary { expr, .. } => self.is_deeply_immutable_module_value(expr),
            ExprKind::Binary { left, right, .. } => {
                self.is_deeply_immutable_module_value(left)
                    && self.is_deeply_immutable_module_value(right)
            }
            ExprKind::TypeCast { expr, .. } => self.is_deeply_immutable_module_value(expr),
            ExprKind::IfExpr {
                then_expr,
                elseifs,
                else_expr,
                ..
            } => {
                self.is_deeply_immutable_module_value(then_expr)
                    && elseifs
                        .iter()
                        .all(|(_, e)| self.is_deeply_immutable_module_value(e))
                    && self.is_deeply_immutable_module_value(else_expr)
            }
            ExprKind::Ident(name) => {
                if let Some(id) = self.resolve_local(name) {
                    matches!(
                        self.bindings[id].module_kind,
                        Some(
                            ModuleBindingKind::ImmutableScalar
                                | ModuleBindingKind::FrozenTable
                                | ModuleBindingKind::Function
                        )
                    )
                } else {
                    ALLOWED_GLOBALS.contains(&name.as_str())
                }
            }
            ExprKind::Field { base, .. } => {
                // Reading a constant field like `math.pi` or `FROZEN.x` is immutable.
                self.is_deeply_immutable_module_value(base)
            }
            ExprKind::Table(_) => false,
            ExprKind::Call { callee, args } => {
                if let Some((lib, member)) = self.resolve_stdlib_call(callee) {
                    if lib == "table" && member == "freeze" {
                        return args.first().is_some_and(|arg0| match &arg0.kind {
                            ExprKind::Table(fields) => fields.iter().all(|f| {
                                let v = match f {
                                    TableField::Named { value, .. }
                                    | TableField::Indexed { value, .. }
                                    | TableField::Positional(value) => value,
                                };
                                self.is_deeply_immutable_module_value(v)
                            }),
                            _ => true,
                        });
                    }
                    if lib == "buffer" && (member == "create" || member == "fromstring") {
                        return false;
                    }
                    if lib == "table" && (member == "create" || member == "clone") {
                        return false;
                    }
                    if matches!(
                        lib.as_str(),
                        "math" | "string" | "bit32" | "vector" | "utf8"
                    ) {
                        return true;
                    }
                }
                if let ExprKind::Ident(fn_name) = &callee.kind {
                    if matches!(
                        fn_name.as_str(),
                        "tonumber" | "tostring" | "type" | "typeof"
                    ) {
                        return true;
                    }
                }
                false
            }
            _ => false,
        }
    }

    fn check_local_function(&mut self, line: u32, name: &str, func: &FuncDef) {
        let is_module = self.function_depth == 0;
        let sig = self.build_func_sig(func);
        self.declare_binding(Binding {
            name: name.to_owned(),
            decl_line: line,
            is_module_scope: is_module,
            module_kind: is_module.then_some(ModuleBindingKind::Function),
            ty: InferredType::Function(Some(Box::new(sig))),
            annotated_ty: None,
            global_alias: None,
            member_alias: None,
            module_alias: None,
            export_fields: BTreeMap::new(),
            string_list: None,
        });
        self.check_func_body(func, false);
    }

    fn check_function_decl(
        &mut self,
        line: u32,
        base: &str,
        base_line: u32,
        fields: &[String],
        method: Option<&str>,
        func: &FuncDef,
    ) {
        let is_method = method.is_some();
        let sig = self.build_func_sig(func);

        if let Some(base_id) = self.resolve_local(base) {
            let is_module_binding = self.bindings[base_id].is_module_scope;
            let aliases_module = self.bindings[base_id].module_alias.is_some();

            if fields.is_empty() && method.is_none() {
                if is_module_binding {
                    self.push_diag(
                        "MUTABLE_MODULE_STATE",
                        line,
                        format!(
                            "reassignment of module-level variable '{base}' via function declaration is forbidden"
                        ),
                        Some("use 'local function' for module-level functions"),
                    );
                }
            } else if is_module_binding {
                let single_export_slot = (fields.len() == 1 && method.is_none())
                    || (fields.is_empty() && method.is_some());
                let is_export_candidate = self.bindings[base_id].module_kind
                    == Some(ModuleBindingKind::ExportTableCandidate);
                if self.function_depth == 0 && single_export_slot && is_export_candidate {
                    let field_name = if let Some(m) = method {
                        m.to_owned()
                    } else {
                        fields[0].clone()
                    };
                    match self.bindings[base_id].export_fields.entry(field_name) {
                        btree_map::Entry::Occupied(entry) => {
                            let duplicate_name = entry.key().clone();
                            self.push_diag(
                                "MUTABLE_MODULE_STATE",
                                line,
                                format!(
                                    "duplicate mutation of module export field '{base}.{duplicate_name}'"
                                ),
                                None,
                            );
                        }
                        btree_map::Entry::Vacant(entry) => {
                            entry.insert(ExportFieldInfo {
                                is_func: true,
                                sig: Some(sig),
                            });
                        }
                    }
                } else {
                    self.push_diag(
                        "MUTABLE_MODULE_STATE",
                        line,
                        format!(
                            "mutating module-level table '{base}' via function declaration is forbidden"
                        ),
                        Some(
                            "only define top-level functions on the returned module export table",
                        ),
                    );
                }
            } else if aliases_module {
                self.push_diag(
                    "MUTABLE_MODULE_STATE",
                    line,
                    format!("mutating module-level table via alias '{base}' is forbidden"),
                    None,
                );
            }
        } else if FORBIDDEN_GLOBALS.contains(&base) {
            self.push_diag(
                "FORBIDDEN_GLOBAL",
                base_line,
                format!("writing to forbidden global '{base}' is not allowed"),
                None,
            );
        } else {
            self.push_diag(
                "GLOBAL_ASSIGNMENT",
                base_line,
                format!(
                    "global function declaration on '{base}' is forbidden in stateless Tethys scripts"
                ),
                Some("declare functions with 'local function' or attach them to a returned module table 'local M = {}'"),
            );
        }

        self.check_func_body(func, is_method);
    }

    fn build_func_sig(&self, func: &FuncDef) -> FuncSig {
        let params = func
            .params
            .iter()
            .map(|p| {
                p.ty.as_ref()
                    .map_or(InferredType::Unknown, |t| self.resolve_type_expr(t))
            })
            .collect();
        let ret = func
            .return_type
            .as_ref()
            .map(|r| self.resolve_return_type(r));
        FuncSig {
            params,
            has_varargs: func.has_varargs,
            ret,
        }
    }

    fn check_func_body(&mut self, func: &FuncDef, bind_self: bool) {
        let ret = func
            .return_type
            .as_ref()
            .map(|r| self.resolve_return_type(r));
        self.function_depth += 1;
        self.return_type_stack.push(ret);
        self.push_scope();

        if bind_self {
            self.declare_binding(Binding {
                name: "self".to_owned(),
                decl_line: func.params.first().map_or(0, |p| p.line),
                is_module_scope: false,
                module_kind: None,
                ty: InferredType::Unknown,
                annotated_ty: None,
                global_alias: None,
                member_alias: None,
                module_alias: None,
                export_fields: BTreeMap::new(),
                string_list: None,
            });
        }

        for param in &func.params {
            let annotated = param.ty.as_ref().map(|t| self.resolve_type_expr(t));
            self.declare_binding(Binding {
                name: param.name.clone(),
                decl_line: param.line,
                is_module_scope: false,
                module_kind: None,
                ty: annotated.clone().unwrap_or(InferredType::Unknown),
                annotated_ty: annotated,
                global_alias: None,
                member_alias: None,
                module_alias: None,
                export_fields: BTreeMap::new(),
                string_list: None,
            });
        }

        self.check_block(&func.body);

        self.pop_scope();
        self.return_type_stack.pop();
        self.function_depth -= 1;
    }

    fn check_assign(&mut self, _stmt_line: u32, targets: &[LValue], values: &[Expr]) {
        let mut rhs_types = Vec::with_capacity(values.len());
        let mut last_tuple = None;
        for (i, val) in values.iter().enumerate() {
            let ty = self.check_expr(val);
            if i + 1 == values.len() {
                last_tuple = self.infer_call_return_tuple(val);
            }
            rhs_types.push(ty);
        }

        for (i, target) in targets.iter().enumerate() {
            let rhs_expr = values.get(i);
            let rhs_ty = if let Some(ty) = rhs_types.get(i) {
                ty.clone()
            } else if let Some(ref tuple) = last_tuple {
                let offset = i - (values.len().saturating_sub(1));
                tuple.get(offset).cloned().unwrap_or(InferredType::Unknown)
            } else {
                InferredType::Nil
            };

            self.check_lvalue_write(target, rhs_expr, &rhs_ty, false);
        }
    }

    fn check_compound_assign(
        &mut self,
        stmt_line: u32,
        target: &LValue,
        op: CompoundOp,
        value: &Expr,
    ) {
        let rhs_ty = self.check_expr(value);
        let lhs_ty = self.infer_lvalue_type(target);

        let bin_op = match op {
            CompoundOp::Add => BinaryOp::Add,
            CompoundOp::Sub => BinaryOp::Sub,
            CompoundOp::Mul => BinaryOp::Mul,
            CompoundOp::Div => BinaryOp::Div,
            CompoundOp::FloorDiv => BinaryOp::FloorDiv,
            CompoundOp::Mod => BinaryOp::Mod,
            CompoundOp::Pow => BinaryOp::Pow,
            CompoundOp::Concat => BinaryOp::Concat,
        };
        let result_ty = self.check_binary_op_types(stmt_line, bin_op, &lhs_ty, &rhs_ty);

        self.check_lvalue_write(target, Some(value), &result_ty, true);
    }

    fn infer_lvalue_type(&self, target: &LValue) -> InferredType {
        match &target.kind {
            LValueKind::Ident(name) => self
                .resolve_local(name)
                .map_or(InferredType::Unknown, |id| self.bindings[id].ty.clone()),
            LValueKind::Field { .. } | LValueKind::Index { .. } => InferredType::Unknown,
        }
    }

    fn check_lvalue_write(
        &mut self,
        target: &LValue,
        rhs_expr: Option<&Expr>,
        rhs_ty: &InferredType,
        is_compound: bool,
    ) {
        match &target.kind {
            LValueKind::Ident(name) => {
                if let Some(id) = self.resolve_local(name) {
                    if self.bindings[id].is_module_scope {
                        self.push_diag(
                            "MUTABLE_MODULE_STATE",
                            target.line,
                            format!(
                                "reassignment of module-level variable '{name}' is forbidden"
                            ),
                            Some(
                                "keep module-level bindings immutable; store mutable state in ECS components or function-local variables",
                            ),
                        );
                    } else if let Some(ref ann) = self.bindings[id].annotated_ty {
                        if !is_assignable(rhs_ty, ann) {
                            self.push_diag(
                                "TYPE_MISMATCH",
                                target.line,
                                format!(
                                    "cannot assign {} to variable '{name}' of type {}",
                                    rhs_ty.display_name(),
                                    ann.display_name()
                                ),
                                None,
                            );
                        }
                    }
                    // If a function-local variable is reassigned to a module binding, update alias.
                    if !self.bindings[id].is_module_scope {
                        if let Some(rhs) = rhs_expr {
                            if let Some(mod_id) = self.resolve_module_root_binding(rhs) {
                                self.bindings[id].module_alias = Some(mod_id);
                            }
                            if let Some(g) = self.resolve_global_alias(rhs) {
                                self.bindings[id].global_alias = Some(g);
                            }
                            if let Some(m) = self.resolve_member_alias(rhs) {
                                self.bindings[id].member_alias = Some(m);
                            }
                        }
                    }
                } else if FORBIDDEN_GLOBALS.contains(&name.as_str()) {
                    self.push_diag(
                        "FORBIDDEN_GLOBAL",
                        target.line,
                        format!("assignment to forbidden global '{name}' is not allowed"),
                        None,
                    );
                } else {
                    self.push_diag(
                        "GLOBAL_ASSIGNMENT",
                        target.line,
                        format!("global assignment to '{name}' is forbidden"),
                        Some("declare variables with 'local'"),
                    );
                }
            }
            LValueKind::Field { base, field } => {
                // Check sub-expressions inside base (e.g. `t[os.clock()].x = 1`).
                self.check_lvalue_base_expr(base);

                // Special case: top-level pure constant / function assignment `M.FIELD = value`
                // on a module `ExportTableCandidate`.
                if !is_compound && self.function_depth == 0 {
                    if let ExprKind::Ident(base_name) = &base.kind {
                        if let Some(base_id) = self.resolve_local(base_name) {
                            if self.bindings[base_id].is_module_scope
                                && self.bindings[base_id].module_kind
                                    == Some(ModuleBindingKind::ExportTableCandidate)
                            {
                                let already_defined =
                                    self.bindings[base_id].export_fields.contains_key(field);
                                if already_defined {
                                    self.push_diag(
                                        "MUTABLE_MODULE_STATE",
                                        target.line,
                                        format!(
                                            "reassignment of module export field '{base_name}.{field}' is forbidden"
                                        ),
                                        None,
                                    );
                                    return;
                                }
                                if let Some(rhs) = rhs_expr {
                                    let val_is_func = self.is_function_expr(rhs);
                                    if val_is_func {
                                        let sig = self.extract_func_sig_from_expr(rhs);
                                        self.bindings[base_id].export_fields.insert(
                                            field.clone(),
                                            ExportFieldInfo { is_func: true, sig },
                                        );
                                        return;
                                    }
                                    if self.is_deeply_immutable_module_value(rhs) {
                                        self.bindings[base_id].export_fields.insert(
                                            field.clone(),
                                            ExportFieldInfo {
                                                is_func: false,
                                                sig: None,
                                            },
                                        );
                                        return;
                                    }
                                    self.push_diag(
                                        "MUTABLE_MODULE_STATE",
                                        target.line,
                                        format!(
                                            "module export field '{base_name}.{field}' must be assigned a pure function or immutable constant"
                                        ),
                                        Some("wrap constant tables in table.freeze(...)"),
                                    );
                                    return;
                                }
                            }
                        }
                    }
                }

                self.check_container_mutation_root(base, target.line, "field write");
            }
            LValueKind::Index { base, index } => {
                self.check_lvalue_base_expr(base);
                let _ = self.check_expr(index);
                self.check_container_mutation_root(base, target.line, "index write");
            }
        }
    }

    fn check_lvalue_base_expr(&mut self, base: &Expr) {
        match &base.kind {
            ExprKind::Ident(name) => {
                // Root identifier check is handled by `check_container_mutation_root`,
                // except we should still catch undeclared/forbidden global reads if not local.
                if self.resolve_local(name).is_none()
                    && !FORBIDDEN_GLOBALS.contains(&name.as_str())
                    && !ALLOWED_GLOBALS.contains(&name.as_str())
                {
                    self.push_diag(
                        "GLOBAL_ASSIGNMENT",
                        base.line,
                        format!("mutating undeclared global '{name}' is forbidden"),
                        Some("declare tables with 'local' inside function scope"),
                    );
                }
            }
            ExprKind::Field { base: inner, .. } => {
                self.check_lvalue_base_expr(inner);
            }
            ExprKind::Index { base: inner, index } => {
                self.check_lvalue_base_expr(inner);
                let _ = self.check_expr(index);
            }
            _ => {
                let _ = self.check_expr(base);
            }
        }
    }

    fn check_container_mutation_root(&mut self, base: &Expr, line: u32, action: &str) {
        if let Some(mod_id) = self.resolve_module_root_binding(base) {
            let mod_name = self.bindings[mod_id].name.clone();
            self.push_diag(
                "MUTABLE_MODULE_STATE",
                line,
                format!(
                    "mutation of module-level binding '{mod_name}' via {action} is forbidden"
                ),
                Some(
                    "module-level bindings must remain strictly immutable; store mutable state in ECS components or function-local tables",
                ),
            );
            return;
        }

        if let Some(global_name) = self.resolve_root_global_name(base) {
            if FORBIDDEN_GLOBALS.contains(&global_name.as_str()) {
                self.push_diag(
                    "FORBIDDEN_GLOBAL",
                    line,
                    format!(
                        "mutating forbidden global '{global_name}' via {action} is not allowed"
                    ),
                    None,
                );
            } else if ALLOWED_GLOBALS.contains(&global_name.as_str()) {
                self.push_diag(
                    "GLOBAL_ASSIGNMENT",
                    line,
                    format!("mutating global library '{global_name}' via {action} is forbidden"),
                    Some("global standard libraries are read-only in Tethys scripts"),
                );
            }
        }
    }

    fn resolve_module_root_binding(&self, expr: &Expr) -> Option<usize> {
        match &expr.kind {
            ExprKind::Ident(name) => {
                let id = self.resolve_local(name)?;
                if self.bindings[id].is_module_scope {
                    Some(id)
                } else {
                    self.bindings[id].module_alias
                }
            }
            ExprKind::Field { base, .. }
            | ExprKind::Index { base, .. }
            | ExprKind::TypeCast { expr: base, .. } => self.resolve_module_root_binding(base),
            _ => None,
        }
    }

    fn resolve_root_global_name(&self, expr: &Expr) -> Option<String> {
        match &expr.kind {
            ExprKind::Ident(name) => {
                if let Some(id) = self.resolve_local(name) {
                    self.bindings[id].global_alias.clone()
                } else {
                    Some(name.clone())
                }
            }
            ExprKind::Field { base, .. }
            | ExprKind::Index { base, .. }
            | ExprKind::TypeCast { expr: base, .. } => self.resolve_root_global_name(base),
            _ => None,
        }
    }

    fn resolve_global_alias(&self, expr: &Expr) -> Option<String> {
        match &expr.kind {
            ExprKind::Ident(name) => {
                if let Some(id) = self.resolve_local(name) {
                    self.bindings[id].global_alias.clone()
                } else if ALLOWED_GLOBALS.contains(&name.as_str())
                    || FORBIDDEN_GLOBALS.contains(&name.as_str())
                {
                    Some(name.clone())
                } else {
                    None
                }
            }
            ExprKind::TypeCast { expr, .. } => self.resolve_global_alias(expr),
            _ => None,
        }
    }

    fn resolve_member_alias(&self, expr: &Expr) -> Option<(String, String)> {
        match &expr.kind {
            ExprKind::Field { base, field } => {
                let lib = self.resolve_global_alias(base)?;
                Some((lib, field.clone()))
            }
            ExprKind::Index { base, index } => {
                let lib = self.resolve_global_alias(base)?;
                if let ExprKind::StringLit(s) = &index.kind {
                    Some((lib, s.clone()))
                } else {
                    None
                }
            }
            ExprKind::Ident(name) => self
                .resolve_local(name)
                .and_then(|id| self.bindings[id].member_alias.clone()),
            ExprKind::TypeCast { expr, .. } => self.resolve_member_alias(expr),
            _ => None,
        }
    }

    fn resolve_stdlib_call(&self, callee: &Expr) -> Option<(String, String)> {
        self.resolve_member_alias(callee)
    }

    fn check_return(&mut self, line: u32, values: &[Expr]) {
        let mut inferred_vals = Vec::with_capacity(values.len());
        for expr in values {
            inferred_vals.push(self.check_expr(expr));
        }

        if self.function_depth == 0 {
            // Module-level return: record exported module table / exported functions.
            if let Some(first) = values.first() {
                self.record_module_export(first);
            }
            return;
        }

        let expected = self.return_type_stack.last().cloned().flatten();
        if let Some(expected_ret) = expected {
            match expected_ret {
                InferredReturn::Single(expected_ty) => {
                    if inferred_vals.is_empty() {
                        if !is_assignable(&InferredType::Nil, &expected_ty) {
                            self.push_diag(
                                "TYPE_MISMATCH",
                                line,
                                format!(
                                    "empty 'return' in function declared to return {}",
                                    expected_ty.display_name()
                                ),
                                None,
                            );
                        }
                    } else if !is_assignable(&inferred_vals[0], &expected_ty) {
                        self.push_diag(
                            "TYPE_MISMATCH",
                            values[0].line,
                            format!(
                                "return value has type {}, expected {}",
                                inferred_vals[0].display_name(),
                                expected_ty.display_name()
                            ),
                            None,
                        );
                    }
                }
                InferredReturn::Tuple(expected_tys) => {
                    if expected_tys.is_empty() {
                        if let Some(first_ty) = inferred_vals.first() {
                            if *first_ty != InferredType::Nil {
                                self.push_diag(
                                    "TYPE_MISMATCH",
                                    values[0].line,
                                    format!(
                                        "returning value of type {} from function declared to return ()",
                                        first_ty.display_name()
                                    ),
                                    None,
                                );
                            }
                        }
                    } else {
                        for (i, exp_ty) in expected_tys.iter().enumerate() {
                            let actual_ty =
                                inferred_vals.get(i).cloned().unwrap_or(InferredType::Nil);
                            if !is_assignable(&actual_ty, exp_ty) {
                                let diag_line = values.get(i).map_or(line, |e| e.line);
                                self.push_diag(
                                    "TYPE_MISMATCH",
                                    diag_line,
                                    format!(
                                        "return value #{} has type {}, expected {}",
                                        i + 1,
                                        actual_ty.display_name(),
                                        exp_ty.display_name()
                                    ),
                                    None,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    fn record_module_export(&mut self, expr: &Expr) {
        match &expr.kind {
            ExprKind::Ident(name) => {
                if let Some(id) = self.resolve_local(name) {
                    if self.bindings[id].is_module_scope {
                        self.exported_table_binding = Some(id);
                    }
                }
            }
            ExprKind::Table(fields) => {
                for field in fields {
                    match field {
                        TableField::Named { name, line, value } => {
                            if self.is_function_expr(value) {
                                self.exported_functions.insert(name.clone());
                            } else if !self.is_deeply_immutable_module_value(value) {
                                self.push_diag(
                                    "MUTABLE_MODULE_STATE",
                                    *line,
                                    format!(
                                        "returned module export field '{name}' contains unfrozen mutable state"
                                    ),
                                    Some("wrap constant tables in table.freeze(...)"),
                                );
                            }
                        }
                        TableField::Indexed { value, .. } | TableField::Positional(value) => {
                            if !self.is_function_expr(value)
                                && !self.is_deeply_immutable_module_value(value)
                            {
                                self.push_diag(
                                    "MUTABLE_MODULE_STATE",
                                    value.line,
                                    "returned module export table contains unfrozen mutable state",
                                    Some("wrap constant tables in table.freeze(...)"),
                                );
                            }
                        }
                    }
                }
            }
            ExprKind::Call { callee, args } => {
                if let Some((lib, member)) = self.resolve_stdlib_call(callee) {
                    if lib == "table" && member == "freeze" {
                        if let Some(arg0) = args.first() {
                            self.record_module_export(arg0);
                        }
                    }
                }
            }
            ExprKind::TypeCast { expr, .. } => {
                self.record_module_export(expr);
            }
            _ => {}
        }
    }

    fn check_expr(&mut self, expr: &Expr) -> InferredType {
        match &expr.kind {
            ExprKind::Nil => InferredType::Nil,
            ExprKind::Bool => InferredType::Boolean,
            ExprKind::Number => InferredType::Number,
            ExprKind::StringLit(_) => InferredType::String,
            ExprKind::Vararg => InferredType::Unknown,
            ExprKind::Ident(name) => self.check_ident_read(name, expr.line),
            ExprKind::Table(fields) => {
                for field in fields {
                    match field {
                        TableField::Named { value, .. } | TableField::Positional(value) => {
                            let _ = self.check_expr(value);
                        }
                        TableField::Indexed { key, value } => {
                            let _ = self.check_expr(key);
                            let _ = self.check_expr(value);
                        }
                    }
                }
                InferredType::Table
            }
            ExprKind::Function(func) => {
                let sig = self.build_func_sig(func);
                self.check_func_body(func, false);
                InferredType::Function(Some(Box::new(sig)))
            }
            ExprKind::IfExpr {
                cond,
                then_expr,
                elseifs,
                else_expr,
            } => {
                let _ = self.check_expr(cond);
                let mut branch_types = vec![self.check_expr(then_expr)];
                for (c, e) in elseifs {
                    let _ = self.check_expr(c);
                    branch_types.push(self.check_expr(e));
                }
                branch_types.push(self.check_expr(else_expr));
                merge_branch_types(branch_types)
            }
            ExprKind::Unary { op, expr: inner } => {
                let inner_ty = self.check_expr(inner);
                self.check_unary_op_type(expr.line, *op, &inner_ty)
            }
            ExprKind::Binary { op, left, right } => {
                let left_ty = self.check_expr(left);
                let right_ty = self.check_expr(right);
                self.check_binary_op_types(expr.line, *op, &left_ty, &right_ty)
            }
            ExprKind::TypeCast { expr: inner, ty } => {
                let _ = self.check_expr(inner);
                self.resolve_type_expr(ty)
            }
            ExprKind::Field { base, field } => self.check_field_access(expr.line, base, field),
            ExprKind::Index { base, index } => self.check_index_access(expr.line, base, index),
            ExprKind::Call { callee, args } => self.check_call_expr(expr.line, callee, args),
            ExprKind::MethodCall { base, method, args } => {
                self.check_method_call(expr.line, base, method, args)
            }
        }
    }

    fn check_ident_read(&mut self, name: &str, line: u32) -> InferredType {
        if let Some(id) = self.resolve_local(name) {
            return self.bindings[id].ty.clone();
        }
        if FORBIDDEN_GLOBALS.contains(&name) {
            self.push_diag(
                "FORBIDDEN_GLOBAL",
                line,
                format!("access to forbidden global '{name}' is not allowed"),
                Some("use deterministic Tethys APIs (tethys.rng, tethys.tick, tethys.dt) instead"),
            );
            return InferredType::Unknown;
        }
        if ALLOWED_GLOBALS.contains(&name) {
            return InferredType::Unknown;
        }
        self.push_diag(
            "UNDECLARED_GLOBAL",
            line,
            format!("read of undeclared global '{name}'"),
            Some("declare local variables explicitly with 'local' or pass values as parameters"),
        );
        InferredType::Unknown
    }

    fn check_field_access(&mut self, line: u32, base: &Expr, field: &str) -> InferredType {
        // Detect member access on forbidden globals (e.g. `os.clock`, `coroutine.create`, `io.open`, `debug.info`).
        if let Some(global_name) = self.resolve_global_alias(base) {
            if FORBIDDEN_GLOBALS.contains(&global_name.as_str()) {
                self.push_diag(
                    "FORBIDDEN_API",
                    line,
                    format!("access to forbidden API '{global_name}.{field}' is not allowed"),
                    Some("use deterministic Tethys APIs instead"),
                );
                return InferredType::Unknown;
            }
            if global_name == "math" && matches!(field, "random" | "randomseed") {
                self.push_diag(
                    "FORBIDDEN_API",
                    line,
                    format!("access to non-deterministic 'math.{field}' is forbidden"),
                    Some("use deterministic 'tethys.rng' instead"),
                );
                return InferredType::Unknown;
            }
            // Infer standard library field types.
            return infer_stdlib_field_type(&global_name, field);
        }

        // Check `base` expression normally if it wasn't a direct stdlib global alias.
        let _ = self.check_expr(base);

        // If accessing a known field on an `ExportTableCandidate`, return its function signature.
        if let ExprKind::Ident(base_name) = &base.kind {
            if let Some(id) = self.resolve_local(base_name) {
                if let Some(finfo) = self.bindings[id].export_fields.get(field) {
                    if finfo.is_func {
                        return InferredType::Function(finfo.sig.clone().map(Box::new));
                    }
                }
            }
        }

        InferredType::Unknown
    }

    fn check_index_access(&mut self, line: u32, base: &Expr, index: &Expr) -> InferredType {
        let _ = self.check_expr(index);
        if let Some(global_name) = self.resolve_global_alias(base) {
            if FORBIDDEN_GLOBALS.contains(&global_name.as_str()) {
                self.push_diag(
                    "FORBIDDEN_API",
                    line,
                    format!("indexing forbidden global '{global_name}' is not allowed"),
                    None,
                );
                return InferredType::Unknown;
            }
            if global_name == "math" {
                match &index.kind {
                    ExprKind::StringLit(s) if s == "random" || s == "randomseed" => {
                        self.push_diag(
                            "FORBIDDEN_API",
                            line,
                            format!("access to non-deterministic 'math[\"{s}\"]' is forbidden"),
                            Some("use deterministic 'tethys.rng' instead"),
                        );
                    }
                    ExprKind::StringLit(_) => {}
                    _ => {
                        self.push_diag(
                            "FORBIDDEN_API",
                            line,
                            "dynamic indexing of 'math' library is forbidden",
                            Some("use static member access such as math.sin(...)"),
                        );
                    }
                }
                return InferredType::Unknown;
            }
            return InferredType::Unknown;
        }

        let _ = self.check_expr(base);
        InferredType::Unknown
    }

    fn check_call_expr(&mut self, line: u32, callee: &Expr, args: &[Expr]) -> InferredType {
        // Resolve stdlib call target (handles direct `table.insert` AND aliased `local ins = table.insert`).
        let stdlib_target = self.resolve_stdlib_call(callee);

        let callee_ty = self.check_expr(callee);
        let mut arg_types = Vec::with_capacity(args.len());
        for arg in args {
            arg_types.push(self.check_expr(arg));
        }

        // Check stdlib table/buffer mutators targeting module-level bindings!
        if let Some((lib, member)) = stdlib_target {
            if lib == "table" && TABLE_MUTATORS.contains(&member.as_str()) {
                let target_arg = if member == "move" && args.len() >= 5 {
                    args.get(4)
                } else {
                    args.first()
                };
                if let Some(target_expr) = target_arg {
                    let action = format!("table.{member}");
                    self.check_container_mutation_root(target_expr, line, &action);
                }
            }
            if lib == "buffer" && BUFFER_MUTATORS.contains(&member.as_str()) {
                if let Some(target_expr) = args.first() {
                    let action = format!("buffer.{member}");
                    self.check_container_mutation_root(target_expr, line, &action);
                }
            }
            return infer_stdlib_call_return(&lib, &member);
        }

        // Check built-in global function return types and `pcall`/`xpcall` mutator forwarding.
        if let ExprKind::Ident(name) = &callee.kind {
            if self.resolve_local(name).is_none() {
                if matches!(name.as_str(), "pcall" | "xpcall") {
                    let forwarded_args_start = if name == "xpcall" { 2 } else { 1 };
                    if let Some(first_fn) = args.first() {
                        if let Some((lib, member)) = self.resolve_stdlib_call(first_fn) {
                            let forwarded = args.get(forwarded_args_start..).unwrap_or(&[]);
                            if lib == "table" && TABLE_MUTATORS.contains(&member.as_str()) {
                                let target_arg = if member == "move" && forwarded.len() >= 5 {
                                    forwarded.get(4)
                                } else {
                                    forwarded.first()
                                };
                                if let Some(target_expr) = target_arg {
                                    let action = format!("{name}(table.{member}, ...)");
                                    self.check_container_mutation_root(target_expr, line, &action);
                                }
                            }
                            if lib == "buffer" && BUFFER_MUTATORS.contains(&member.as_str()) {
                                if let Some(target_expr) = forwarded.first() {
                                    let action = format!("{name}(buffer.{member}, ...)");
                                    self.check_container_mutation_root(target_expr, line, &action);
                                }
                            }
                        }
                    }
                    return InferredType::Boolean;
                }
                return match name.as_str() {
                    "tostring" | "type" | "typeof" => InferredType::String,
                    "tonumber" => {
                        InferredType::Union(vec![InferredType::Number, InferredType::Nil])
                    }
                    _ => InferredType::Unknown,
                };
            }
        }

        // Check arity and argument types for known local / module function signatures.
        if let InferredType::Function(Some(sig)) = callee_ty {
            self.check_call_against_sig(line, &sig, args, &arg_types);
            return match sig.ret {
                Some(InferredReturn::Single(ty)) => ty,
                Some(InferredReturn::Tuple(ref tys)) => {
                    tys.first().cloned().unwrap_or(InferredType::Nil)
                }
                None => InferredType::Unknown,
            };
        }

        InferredType::Unknown
    }

    fn check_call_against_sig(
        &mut self,
        call_line: u32,
        sig: &FuncSig,
        args: &[Expr],
        arg_types: &[InferredType],
    ) {
        let last_arg_may_expand = args.last().is_some_and(|e| {
            matches!(
                e.kind,
                ExprKind::Vararg | ExprKind::Call { .. } | ExprKind::MethodCall { .. }
            )
        });

        let mut required_count = sig.params.len();
        while required_count > 0
            && is_assignable(&InferredType::Nil, &sig.params[required_count - 1])
        {
            required_count -= 1;
        }

        if !last_arg_may_expand && args.len() < required_count {
            self.push_diag(
                "ARITY_MISMATCH",
                call_line,
                format!(
                    "too few arguments: expected at least {required_count}, got {}",
                    args.len()
                ),
                None,
            );
        }

        if !sig.has_varargs && args.len() > sig.params.len() {
            self.push_diag(
                "ARITY_MISMATCH",
                call_line,
                format!(
                    "too many arguments: expected at most {}, got {}",
                    sig.params.len(),
                    args.len()
                ),
                None,
            );
        }

        for (i, (arg_expr, arg_ty)) in args.iter().zip(arg_types.iter()).enumerate() {
            if let Some(expected_ty) = sig.params.get(i) {
                if !is_assignable(arg_ty, expected_ty) {
                    self.push_diag(
                        "TYPE_MISMATCH",
                        arg_expr.line,
                        format!(
                            "argument #{} has type {}, expected {}",
                            i + 1,
                            arg_ty.display_name(),
                            expected_ty.display_name()
                        ),
                        None,
                    );
                }
            }
        }
    }

    fn check_method_call(
        &mut self,
        line: u32,
        base: &Expr,
        method: &str,
        args: &[Expr],
    ) -> InferredType {
        // Check forbidden global method calls such as `os:clock()` or `coroutine:create()`.
        if let Some(global_name) = self.resolve_global_alias(base) {
            if FORBIDDEN_GLOBALS.contains(&global_name.as_str()) {
                self.push_diag(
                    "FORBIDDEN_API",
                    line,
                    format!(
                        "calling method '{global_name}:{method}' on forbidden global is not allowed"
                    ),
                    None,
                );
            }
        } else {
            let _ = self.check_expr(base);
        }

        for arg in args {
            let _ = self.check_expr(arg);
        }

        // Detect `world:query({ "CompA", "CompB" }, ...)` and validate against ComponentCatalog.
        if method == "query" {
            if let Some(first_arg) = args.first() {
                if let Some(components) = self.extract_static_string_list(first_arg) {
                    for (comp_name, comp_line) in components {
                        self.queried_components.insert(comp_name.clone());
                        if let Some(catalog) = self.catalog {
                            if catalog.by_name(&comp_name).is_none() {
                                self.push_diag(
                                    "UNKNOWN_COMPONENT",
                                    comp_line,
                                    format!(
                                        "unknown component '{comp_name}' in query; not registered in ComponentCatalog"
                                    ),
                                    Some(
                                        "check spelling against native tethys-sim components and schemas/components.json",
                                    ),
                                );
                            }
                        }
                    }
                }
            }
        }

        InferredType::Unknown
    }

    fn extract_static_string_list(&self, expr: &Expr) -> Option<Vec<(String, u32)>> {
        match &expr.kind {
            ExprKind::Table(fields) => {
                let mut out = Vec::new();
                for field in fields {
                    if let TableField::Positional(elem) = field {
                        if let ExprKind::StringLit(s) = &elem.kind {
                            out.push((s.clone(), elem.line));
                        }
                    }
                }
                Some(out)
            }
            ExprKind::Call { callee, args } => {
                if let Some((lib, member)) = self.resolve_stdlib_call(callee) {
                    if lib == "table" && member == "freeze" {
                        return args
                            .first()
                            .and_then(|a| self.extract_static_string_list(a));
                    }
                }
                None
            }
            ExprKind::Ident(name) => self
                .resolve_local(name)
                .and_then(|id| self.bindings[id].string_list.clone()),
            ExprKind::TypeCast { expr, .. } => self.extract_static_string_list(expr),
            _ => None,
        }
    }

    fn infer_call_return_tuple(&self, expr: &Expr) -> Option<Vec<InferredType>> {
        let ExprKind::Call { callee, .. } = &expr.kind else {
            return None;
        };
        if let ExprKind::Ident(name) = &callee.kind {
            if let Some(id) = self.resolve_local(name) {
                if let InferredType::Function(Some(sig)) = &self.bindings[id].ty {
                    if let Some(InferredReturn::Tuple(tys)) = &sig.ret {
                        return Some(tys.clone());
                    }
                }
            } else if matches!(name.as_str(), "pcall" | "xpcall") {
                return Some(vec![InferredType::Boolean, InferredType::Unknown]);
            }
        }
        None
    }

    fn check_unary_op_type(
        &mut self,
        line: u32,
        op: UnaryOp,
        inner: &InferredType,
    ) -> InferredType {
        match op {
            UnaryOp::Not => InferredType::Boolean,
            UnaryOp::Neg => match inner {
                InferredType::Number => InferredType::Number,
                InferredType::Vector => InferredType::Vector,
                InferredType::Unknown | InferredType::Named(_) => InferredType::Unknown,
                InferredType::Union(members) => {
                    if members.iter().all(|m| {
                        matches!(
                            m,
                            InferredType::Number | InferredType::Vector | InferredType::Unknown
                        )
                    }) {
                        inner.clone()
                    } else {
                        self.push_diag(
                            "TYPE_MISMATCH",
                            line,
                            format!("cannot apply unary '-' to {}", inner.display_name()),
                            None,
                        );
                        InferredType::Unknown
                    }
                }
                other => {
                    self.push_diag(
                        "TYPE_MISMATCH",
                        line,
                        format!("cannot apply unary '-' to {}", other.display_name()),
                        None,
                    );
                    InferredType::Unknown
                }
            },
            UnaryOp::Len => match inner {
                InferredType::String
                | InferredType::Table
                | InferredType::Unknown
                | InferredType::Named(_) => InferredType::Number,
                other => {
                    self.push_diag(
                        "TYPE_MISMATCH",
                        line,
                        format!(
                            "cannot apply length operator '#' to {}",
                            other.display_name()
                        ),
                        None,
                    );
                    InferredType::Number
                }
            },
        }
    }

    fn check_binary_op_types(
        &mut self,
        line: u32,
        op: BinaryOp,
        left: &InferredType,
        right: &InferredType,
    ) -> InferredType {
        match op {
            BinaryOp::Eq | BinaryOp::Neq => InferredType::Boolean,
            BinaryOp::And => {
                if *left == InferredType::Boolean && *right == InferredType::Boolean {
                    InferredType::Boolean
                } else {
                    right.clone()
                }
            }
            BinaryOp::Or => {
                if left == right {
                    left.clone()
                } else if let InferredType::Union(members) = left {
                    let non_nil: Vec<_> = members
                        .iter()
                        .filter(|m| **m != InferredType::Nil)
                        .cloned()
                        .collect();
                    if non_nil.len() == 1 && non_nil[0] == *right {
                        right.clone()
                    } else {
                        InferredType::Unknown
                    }
                } else {
                    InferredType::Unknown
                }
            }
            BinaryOp::Concat => {
                let valid = |t: &InferredType| {
                    matches!(
                        t,
                        InferredType::String
                            | InferredType::Number
                            | InferredType::Unknown
                            | InferredType::Named(_)
                    )
                };
                if !valid(left) || !valid(right) {
                    self.push_diag(
                        "TYPE_MISMATCH",
                        line,
                        format!(
                            "cannot concatenate {} and {} with '..'",
                            left.display_name(),
                            right.display_name()
                        ),
                        None,
                    );
                }
                InferredType::String
            }
            BinaryOp::Lt | BinaryOp::LtEq | BinaryOp::Gt | BinaryOp::GtEq => {
                let compatible = matches!(
                    (left, right),
                    (InferredType::Number, InferredType::Number)
                        | (InferredType::String, InferredType::String)
                        | (InferredType::Unknown, _)
                        | (_, InferredType::Unknown)
                        | (InferredType::Named(_), _)
                        | (_, InferredType::Named(_))
                );
                if !compatible {
                    self.push_diag(
                        "TYPE_MISMATCH",
                        line,
                        format!(
                            "cannot compare {} and {} with ordering operator",
                            left.display_name(),
                            right.display_name()
                        ),
                        None,
                    );
                }
                InferredType::Boolean
            }
            BinaryOp::Add
            | BinaryOp::Sub
            | BinaryOp::Mul
            | BinaryOp::Div
            | BinaryOp::FloorDiv
            | BinaryOp::Mod
            | BinaryOp::Pow => {
                let allows_vector = matches!(
                    op,
                    BinaryOp::Add
                        | BinaryOp::Sub
                        | BinaryOp::Mul
                        | BinaryOp::Div
                        | BinaryOp::FloorDiv
                );
                let result = match (left, right) {
                    (InferredType::Number, InferredType::Number) => Some(InferredType::Number),
                    (InferredType::Vector, InferredType::Vector) if allows_vector => {
                        Some(InferredType::Vector)
                    }
                    (InferredType::Vector, InferredType::Number)
                    | (InferredType::Number, InferredType::Vector)
                        if matches!(op, BinaryOp::Mul | BinaryOp::Div | BinaryOp::FloorDiv) =>
                    {
                        Some(InferredType::Vector)
                    }
                    (InferredType::Unknown, InferredType::Number)
                    | (InferredType::Number, InferredType::Unknown) => Some(InferredType::Number),
                    (InferredType::Unknown, InferredType::Vector)
                    | (InferredType::Vector, InferredType::Unknown)
                        if allows_vector =>
                    {
                        Some(InferredType::Vector)
                    }
                    (InferredType::Unknown, InferredType::Unknown)
                    | (InferredType::Named(_), InferredType::Unknown)
                    | (InferredType::Unknown, InferredType::Named(_))
                    | (InferredType::Named(_), InferredType::Number)
                    | (InferredType::Number, InferredType::Named(_))
                    | (InferredType::Named(_), InferredType::Named(_)) => {
                        Some(InferredType::Unknown)
                    }
                    _ => None,
                };
                if let Some(ty) = result {
                    ty
                } else {
                    self.push_diag(
                        "TYPE_MISMATCH",
                        line,
                        format!(
                            "incompatible operands {} and {} for arithmetic operator",
                            left.display_name(),
                            right.display_name()
                        ),
                        None,
                    );
                    InferredType::Unknown
                }
            }
        }
    }

    fn resolve_return_type(&self, ret: &ReturnType) -> InferredReturn {
        match ret {
            ReturnType::Single(t) => InferredReturn::Single(self.resolve_type_expr(t)),
            ReturnType::Tuple(tys) => {
                InferredReturn::Tuple(tys.iter().map(|t| self.resolve_type_expr(t)).collect())
            }
        }
    }

    fn resolve_type_expr(&self, ty: &TypeExpr) -> InferredType {
        let mut visited = BTreeSet::new();
        self.resolve_type_expr_inner(ty, &mut visited)
    }

    fn resolve_type_expr_inner(
        &self,
        ty: &TypeExpr,
        visited: &mut BTreeSet<String>,
    ) -> InferredType {
        match ty {
            TypeExpr::Nil => InferredType::Nil,
            TypeExpr::Boolean | TypeExpr::LiteralBool => InferredType::Boolean,
            TypeExpr::Number => InferredType::Number,
            TypeExpr::String | TypeExpr::LiteralString => InferredType::String,
            TypeExpr::Any | TypeExpr::Unknown | TypeExpr::Never => InferredType::Unknown,
            TypeExpr::Buffer => InferredType::Buffer,
            TypeExpr::Vector => InferredType::Vector,
            TypeExpr::Table => InferredType::Table,
            TypeExpr::Function { params, ret } => {
                let p = params
                    .iter()
                    .map(|t| self.resolve_type_expr_inner(t, visited))
                    .collect();
                let r = match ret.as_ref() {
                    ReturnType::Single(t) => {
                        InferredReturn::Single(self.resolve_type_expr_inner(t, visited))
                    }
                    ReturnType::Tuple(ts) => InferredReturn::Tuple(
                        ts.iter()
                            .map(|t| self.resolve_type_expr_inner(t, visited))
                            .collect(),
                    ),
                };
                InferredType::Function(Some(Box::new(FuncSig {
                    params: p,
                    has_varargs: false,
                    ret: Some(r),
                })))
            }
            TypeExpr::Named(name) => {
                if let Some(alias_ty) = self.type_aliases.get(name) {
                    if visited.insert(name.clone()) {
                        let resolved = self.resolve_type_expr_inner(alias_ty, visited);
                        visited.remove(name);
                        return resolved;
                    }
                }
                InferredType::Named(name.clone())
            }
            TypeExpr::Optional(inner) => {
                let inner_ty = self.resolve_type_expr_inner(inner, visited);
                flatten_union(vec![inner_ty, InferredType::Nil])
            }
            TypeExpr::Union(members) => {
                let resolved = members
                    .iter()
                    .map(|m| self.resolve_type_expr_inner(m, visited))
                    .collect();
                flatten_union(resolved)
            }
            TypeExpr::Intersection(members) => {
                let resolved: Vec<_> = members
                    .iter()
                    .map(|m| self.resolve_type_expr_inner(m, visited))
                    .collect();
                if resolved
                    .iter()
                    .all(|t| matches!(t, InferredType::Table | InferredType::Named(_)))
                {
                    InferredType::Table
                } else {
                    InferredType::Unknown
                }
            }
        }
    }
}

impl InferredType {
    fn display_name(&self) -> String {
        match self {
            Self::Nil => "nil".to_owned(),
            Self::Boolean => "boolean".to_owned(),
            Self::Number => "number".to_owned(),
            Self::String => "string".to_owned(),
            Self::Buffer => "buffer".to_owned(),
            Self::Vector => "vector".to_owned(),
            Self::Table => "table".to_owned(),
            Self::Function(_) => "function".to_owned(),
            Self::Named(n) => n.clone(),
            Self::Union(ms) => ms
                .iter()
                .map(Self::display_name)
                .collect::<Vec<_>>()
                .join(" | "),
            Self::Unknown => "unknown".to_owned(),
        }
    }
}

fn flatten_union(types: Vec<InferredType>) -> InferredType {
    let mut flat = Vec::new();
    for ty in types {
        match ty {
            InferredType::Union(inner) => {
                for m in inner {
                    if !flat.contains(&m) {
                        flat.push(m);
                    }
                }
            }
            other => {
                if !flat.contains(&other) {
                    flat.push(other);
                }
            }
        }
    }
    if flat.len() == 1 {
        flat.into_iter().next().unwrap_or(InferredType::Unknown)
    } else {
        InferredType::Union(flat)
    }
}

fn merge_branch_types(types: Vec<InferredType>) -> InferredType {
    if types.is_empty() {
        return InferredType::Unknown;
    }
    if types.contains(&InferredType::Unknown) {
        return InferredType::Unknown;
    }
    flatten_union(types)
}

fn is_assignable(actual: &InferredType, expected: &InferredType) -> bool {
    if *actual == InferredType::Unknown || *expected == InferredType::Unknown {
        return true;
    }
    if actual == expected {
        return true;
    }
    match (actual, expected) {
        (_, InferredType::Union(members)) => {
            if let InferredType::Union(act_members) = actual {
                act_members
                    .iter()
                    .all(|am| members.iter().any(|em| is_assignable(am, em)))
            } else {
                members.iter().any(|em| is_assignable(actual, em))
            }
        }
        (InferredType::Union(act_members), _) => {
            act_members.iter().all(|am| is_assignable(am, expected))
        }
        (InferredType::Function(_), InferredType::Function(_)) => true,
        // Named host/component types (e.g. `Transform3D`, `World`, `Vec3`) represent table/userdata
        // values and are compatible with `table`, `vector`, or matching named types, but NOT with
        // unrelated primitive scalars like `string`, `boolean`, `number`, `nil`, `buffer`, `function`.
        (InferredType::Table, InferredType::Named(_))
        | (InferredType::Named(_), InferredType::Table) => true,
        (InferredType::Named(_), InferredType::Named(_)) => true,
        _ => false,
    }
}

fn infer_stdlib_field_type(lib: &str, field: &str) -> InferredType {
    match (lib, field) {
        ("math", "pi" | "huge") => InferredType::Number,
        ("tethys", "tick" | "dt") => InferredType::Number,
        _ => InferredType::Unknown,
    }
}

fn infer_stdlib_call_return(lib: &str, member: &str) -> InferredType {
    match (lib, member) {
        (
            "math",
            "abs" | "acos" | "asin" | "atan" | "atan2" | "ceil" | "clamp" | "cos" | "cosh" | "deg"
            | "exp" | "floor" | "fmod" | "frexp" | "ldexp" | "lerp" | "log" | "log10" | "map"
            | "max" | "min" | "modf" | "noise" | "pow" | "rad" | "round" | "sign" | "sin" | "sinh"
            | "sqrt" | "tan" | "tanh",
        ) => InferredType::Number,
        ("string", "len" | "byte") => InferredType::Number,
        ("string", "char" | "format" | "lower" | "rep" | "reverse" | "sub" | "upper") => {
            InferredType::String
        }
        ("bit32", "btest") => InferredType::Boolean,
        ("bit32", _) => InferredType::Number,
        ("vector", "magnitude" | "dot" | "angle") => InferredType::Number,
        (
            "vector",
            "create" | "normalize" | "cross" | "abs" | "floor" | "ceil" | "sign" | "clamp" | "min"
            | "max" | "lerp",
        ) => InferredType::Vector,
        ("buffer", "create" | "fromstring") => InferredType::Buffer,
        ("buffer", "tostring" | "readstring") => InferredType::String,
        ("buffer", m) if m == "len" || m.starts_with("read") => InferredType::Number,
        ("table", "create" | "clone" | "freeze" | "pack") => InferredType::Table,
        ("table", "concat") => InferredType::String,
        ("table", "isfrozen") => InferredType::Boolean,
        _ => InferredType::Unknown,
    }
}
