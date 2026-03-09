use anyhow::{bail, Result};
use spacetimedb_execution::{
    dml::{MutDatastore, MutExecutor},
    pipelined::ProjectListExecutor,
    Datastore, DeltaStore,
};
use spacetimedb_expr::expr::RelExpr;
use spacetimedb_expr::{
    check::{parse_and_type_sub, SchemaView},
    expr::ProjectList,
    rls::{resolve_views_for_sql, resolve_views_for_sub},
    statement::{parse_and_type_sql, Statement, DML},
};
use spacetimedb_lib::{identity::AuthCtx, metrics::ExecutionMetrics, ProductValue};
use spacetimedb_physical_plan::{
    compile::{compile_dml_plan, compile_select, compile_select_list},
    plan::{ProjectListPlan, ProjectPlan},
};
use spacetimedb_primitives::TableId;
use spacetimedb_schema::table_name::TableName;

/// DIRTY HACK ALERT: Maximum allowed length, in UTF-8 bytes, of SQL queries.
/// Any query longer than this will be rejected.
/// This prevents a stack overflow when compiling queries with deeply-nested `AND` and `OR` conditions.
const MAX_SQL_LENGTH: usize = 50_000;

pub fn compile_subscription(
    sql: &str,
    tx: &impl SchemaView,
    auth: &AuthCtx,
) -> Result<(Vec<ProjectPlan>, TableId, TableName, bool)> {
    if sql.len() > MAX_SQL_LENGTH {
        bail!("SQL query exceeds maximum allowed length: \"{sql:.120}...\"")
    }

    let (plan, mut has_param) = parse_and_type_sub(sql, tx, auth)?;

    // `resolve_views_for_sub` expands view references into their underlying query definitions.
    // For sender-scoped views, that expansion can erase the visible view reference from the plan,
    // so we must detect them before expansion in order to salt the subscription hash by identity.
    let reads_non_anonymous_view = {
        let mut reads_view = false;
        let expr = match &plan {
            spacetimedb_expr::expr::ProjectName::None(expr)
            | spacetimedb_expr::expr::ProjectName::Some(expr, _) => expr,
        };
        expr.visit(&mut |expr| {
            if let RelExpr::RelVar(relvar) = expr {
                reads_view |= relvar.schema.is_view() && !relvar.schema.is_anonymous_view();
            }
        });
        reads_view
    };

    let Some(return_id) = plan.return_table_id() else {
        bail!("Failed to determine TableId for query")
    };

    let Some(return_name) = tx.schema_for_table(return_id).map(|schema| schema.table_name.clone()) else {
        bail!("TableId `{return_id}` does not exist")
    };

    // Resolve any RLS filters
    let plan_fragments = resolve_views_for_sub(tx, plan, auth, &mut has_param)?
        .into_iter()
        .map(compile_select)
        .collect::<Vec<_>>();

    // Does this subscription read from a client-specific view?
    // If so, it is as if the view is parameterized by `:sender`.
    // We must know this in order to generate the correct query hash.
    let reads_view = reads_non_anonymous_view || plan_fragments.iter().any(|plan| plan.reads_from_view(false));

    Ok((plan_fragments, return_id, return_name, has_param || reads_view))
}

/// A utility for parsing and type checking a sql statement
pub fn compile_sql_stmt(sql: &str, tx: &impl SchemaView, auth: &AuthCtx) -> Result<Statement> {
    if sql.len() > MAX_SQL_LENGTH {
        bail!("SQL query exceeds maximum allowed length: \"{sql:.120}...\"")
    }

    match parse_and_type_sql(sql, tx, auth)? {
        stmt @ Statement::DML(_) => Ok(stmt),
        Statement::Select(expr) => Ok(Statement::Select(resolve_views_for_sql(tx, expr, auth)?)),
    }
}

/// A utility for executing a sql select statement
pub fn execute_select_stmt<Tx: Datastore + DeltaStore>(
    auth: &AuthCtx,
    stmt: ProjectList,
    tx: &Tx,
    metrics: &mut ExecutionMetrics,
    check_row_limit: impl Fn(ProjectListPlan) -> Result<ProjectListPlan>,
) -> Result<Vec<ProductValue>> {
    let plan = compile_select_list(stmt).optimize(auth)?;
    let plan = check_row_limit(plan)?;
    let plan = ProjectListExecutor::from(plan);
    let mut rows = vec![];
    plan.execute(tx, metrics, &mut |row| {
        rows.push(row);
        Ok(())
    })?;
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::compile_subscription;
    use spacetimedb_expr::check::SchemaView;
    use spacetimedb_lib::{identity::AuthCtx, sats::raw_identifier::RawIdentifier, AlgebraicType, Identity, ProductType};
    use spacetimedb_lib::db::raw_def::v9::RawModuleDefV9Builder;
    use spacetimedb_primitives::TableId;
    use spacetimedb_schema::{
        def::ModuleDef,
        schema::{Schema, TableOrViewSchema, TableSchema},
    };
    use std::sync::Arc;

    struct SchemaViewer {
        module_def: ModuleDef,
    }

    impl SchemaViewer {
        fn table_id_for_name(name: &str) -> Option<TableId> {
            match name {
                "games" => Some(TableId(0)),
                _ => None,
            }
        }

        fn schema_for_name(&self, name: &str) -> Option<Arc<TableOrViewSchema>> {
            self.module_def
                .table(name)
                .zip(Self::table_id_for_name(name))
                .map(|(def, table_id)| Arc::new(TableSchema::from_module_def(&self.module_def, def, (), table_id)))
                .map(TableOrViewSchema::from)
                .map(Arc::new)
                .or_else(|| {
                    self.module_def
                        .view(name)
                        .map(|def| TableSchema::from_view_def_for_datastore(&self.module_def, def))
                        .map(Arc::new)
                        .map(TableOrViewSchema::from)
                        .map(Arc::new)
                })
        }
    }

    impl SchemaView for SchemaViewer {
        fn table_id(&self, name: &str) -> Option<TableId> {
            self.schema_for_name(name).map(|schema| schema.table_id)
        }

        fn schema(&self, name: &str) -> Option<Arc<TableOrViewSchema>> {
            self.schema_for_name(name)
        }

        fn schema_for_table(&self, table_id: TableId) -> Option<Arc<TableOrViewSchema>> {
            ["games", "my_games", "all_games"]
                .into_iter()
                .find_map(|name| {
                    let schema = self.schema_for_name(name)?;
                    (schema.table_id == table_id).then_some(schema)
                })
        }

        fn rls_rules_for_table(&self, table_id: TableId) -> anyhow::Result<Vec<Box<str>>> {
            let table_name = self
                .schema_for_table(table_id)
                .map(|schema| schema.table_name.to_string())
                .unwrap();
            Ok(match table_name.as_str() {
                "my_games" => vec!["select * from games where corp_player = :sender".into()],
                "all_games" => vec!["select * from games".into()],
                _ => vec![],
            })
        }
    }

    fn build_view_def(
        builder: &mut RawModuleDefV9Builder,
        name: &str,
        columns: impl Into<ProductType>,
        is_anonymous: bool,
    ) {
        let name = RawIdentifier::new(name);
        let product_type = AlgebraicType::from(columns.into());
        let type_ref = builder.add_algebraic_type([], name.clone(), product_type, true);
        let return_type = AlgebraicType::array(AlgebraicType::Ref(type_ref));
        builder.add_view(name, 0, true, is_anonymous, ProductType::unit(), return_type);
    }

    fn module_def() -> ModuleDef {
        let mut builder = RawModuleDefV9Builder::new();
        builder.build_table_with_new_type(
            RawIdentifier::new("games"),
            ProductType::from([
                ("corp_player", AlgebraicType::identity()),
                ("clicks", AlgebraicType::U8),
            ]),
            true,
        );
        build_view_def(
            &mut builder,
            "my_games",
            [
                ("corp_player", AlgebraicType::identity()),
                ("clicks", AlgebraicType::U8),
            ],
            false,
        );
        build_view_def(
            &mut builder,
            "all_games",
            [
                ("corp_player", AlgebraicType::identity()),
                ("clicks", AlgebraicType::U8),
            ],
            true,
        );
        builder.finish().try_into().expect("failed to build module def")
    }

    #[test]
    fn direct_non_anonymous_view_subscriptions_are_parameterized() {
        let tx = SchemaViewer { module_def: module_def() };
        let auth = AuthCtx::new(Identity::ZERO, Identity::ONE);

        let (_, _, _, has_param) = compile_subscription("select * from my_games", &tx, &auth).unwrap();

        assert!(has_param, "sender-scoped views must use identity-salted subscription hashes");
    }

    #[test]
    fn direct_anonymous_view_subscriptions_are_not_parameterized() {
        let tx = SchemaViewer { module_def: module_def() };
        let auth = AuthCtx::new(Identity::ZERO, Identity::ONE);

        let (_, _, _, has_param) = compile_subscription("select * from all_games", &tx, &auth).unwrap();

        assert!(!has_param, "anonymous views should remain shareable across identities");
    }
}

/// A utility for executing a sql dml statement
pub fn execute_dml_stmt<Tx: MutDatastore>(
    auth: &AuthCtx,
    stmt: DML,
    tx: &mut Tx,
    metrics: &mut ExecutionMetrics,
) -> Result<()> {
    let plan = compile_dml_plan(stmt).optimize(auth)?;
    let plan = MutExecutor::from(plan);
    plan.execute(tx, metrics)
}
