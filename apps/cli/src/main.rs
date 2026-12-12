use std::env;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, bail};
use pallavi_application::{BootstrapOwnerOutcome, SecurityGovernanceUseCase, SecurityRepository};
use pallavi_infrastructure::{
    AppConfig, BootstrapMode, PgSecurityStore, connect_pool, run_migrations,
};
use serde_json::json;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty()
        || args
            .iter()
            .any(|a| a == "-h" || a == "--help" || a == "help")
    {
        print_usage();
        return Ok(());
    }

    let command = args[0].as_str();
    let rest = &args[1..];
    match command {
        "bootstrap-owner" => cmd_bootstrap_owner(rest).await,
        "list-principals" => cmd_list_principals(rest).await,
        "auth-status" => cmd_auth_status().await,
        other => bail!("unknown command '{other}'. Run `pallavi-cli --help` for usage."),
    }
}

fn print_usage() {
    println!(
        "PALLAVI Administrative CLI\n\n\
         USAGE:\n\
         \tcargo run -p pallavi-cli -- <COMMAND> [OPTIONS]\n\n\
         COMMANDS:\n\
         \tbootstrap-owner [--external-key <key>] [--display-name <name>] [--label <label>] [--json]\n\
         \t\tIdempotently creates the one-time initial Owner principal and prints its token once.\n\
         \tlist-principals [--json]\n\
         \t\tLists registered principals and their capabilities from PostgreSQL.\n\
         \tauth-status\n\
         \t\tDisplays active authentication configuration (without printing any secrets)."
    );
}

fn flag_value(args: &[String], flag: &str) -> anyhow::Result<Option<String>> {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if arg == flag {
            let val = iter
                .next()
                .with_context(|| format!("missing value after '{flag}'"))?;
            return Ok(Some(val.clone()));
        }
    }
    Ok(None)
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

async fn cmd_bootstrap_owner(args: &[String]) -> anyhow::Result<()> {
    let config = AppConfig::from_env().context("failed loading configuration")?;
    if config.auth.bootstrap_mode == BootstrapMode::Disabled {
        bail!("PALLAVI_BOOTSTRAP_MODE=disabled; CLI bootstrap is disabled");
    }

    let external_key = flag_value(args, "--external-key")?.unwrap_or_else(|| "owner".to_owned());
    let display_name =
        flag_value(args, "--display-name")?.unwrap_or_else(|| "Local Owner".to_owned());
    let label = flag_value(args, "--label")?.unwrap_or_else(|| "bootstrap-owner-token".to_owned());
    let as_json = has_flag(args, "--json");

    let pool = connect_pool(&config.database).await?;
    run_migrations(&pool).await?;
    let store = Arc::new(PgSecurityStore::new(pool));
    let use_case = SecurityGovernanceUseCase::new(
        store,
        None,
        config.auth.token_ttl,
        config.auth.approval_ttl,
    );

    match use_case
        .bootstrap_owner(&external_key, &display_name, &label)
        .await?
    {
        BootstrapOwnerOutcome::Created {
            principal,
            credential,
            token,
        } => {
            if as_json {
                let payload = json!({
                    "status": "created",
                    "principal_id": principal.id,
                    "external_key": principal.external_key,
                    "credential_id": credential.id,
                    "token_prefix": credential.token_prefix,
                    "expires_at": credential.expires_at,
                    "api_token": token.expose_once(),
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                println!("=== PALLAVI Owner Bootstrap Complete ===");
                println!("Principal ID   : {}", principal.id);
                println!("External Key   : {}", principal.external_key);
                println!("Credential ID  : {}", credential.id);
                println!("Token Prefix   : {}", credential.token_prefix);
                println!();
                println!("ONE-TIME API TOKEN (save securely now; never shown again):");
                println!("{}", token.expose_once());
            }
        }
        BootstrapOwnerOutcome::AlreadyBootstrapped {
            principal_id,
            external_key,
        } => {
            if as_json {
                let payload = json!({
                    "status": "already_bootstrapped",
                    "principal_id": principal_id,
                    "external_key": external_key,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                println!(
                    "Owner already bootstrapped (principal_id={principal_id}, external_key={external_key}). No credential was overwritten."
                );
            }
        }
    }

    Ok(())
}

async fn cmd_list_principals(args: &[String]) -> anyhow::Result<()> {
    let config = AppConfig::from_env().context("failed loading configuration")?;
    let pool = connect_pool(&config.database).await?;
    let store = PgSecurityStore::new(pool);
    let principals = store.list_principals().await?;

    if has_flag(args, "--json") {
        println!("{}", serde_json::to_string_pretty(&principals)?);
        return Ok(());
    }

    if principals.is_empty() {
        println!("No principals found. Run `bootstrap-owner` first.");
        return Ok(());
    }
    for p in principals {
        let caps: Vec<&str> = p.capabilities.iter().map(|c| c.as_str()).collect();
        println!(
            "{} | {} | type={} | role={} | status={} | caps=[{}]",
            p.id,
            p.external_key,
            p.principal_type.as_str(),
            p.role_template.as_str(),
            p.status.as_str(),
            caps.join(", ")
        );
    }
    Ok(())
}

async fn cmd_auth_status() -> anyhow::Result<()> {
    let config = AppConfig::from_env().context("failed loading configuration")?;
    let pool = connect_pool(&config.database).await?;
    let store = PgSecurityStore::new(pool);
    let principals = store.list_principals().await?;
    let bootstrap_present = principals.iter().any(|p| p.is_bootstrap_owner);
    let ttl_label = config.auth.token_ttl.map_or_else(
        || "none".to_owned(),
        |d: Duration| format!("{}s", d.as_secs()),
    );

    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "environment": format!("{:?}", config.environment).to_ascii_lowercase(),
            "bind_host": config.server.host,
            "auth_enabled": config.auth.enabled,
            "token_ttl": ttl_label,
            "approval_ttl_secs": config.auth.approval_ttl.as_secs(),
            "bootstrap_mode": format!("{:?}", config.auth.bootstrap_mode).to_ascii_lowercase(),
            "bootstrap_owner_exists": bootstrap_present,
            "principal_count": principals.len(),
        }))?
    );
    Ok(())
}
