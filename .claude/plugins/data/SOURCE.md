# Data plugin source

- Plugin: `data` 1.1.0 by Anthropic
- Repository: [anthropics/knowledge-work-plugins](https://github.com/anthropics/knowledge-work-plugins/tree/93a4bd1e3f6d2fcdb8a826e036fe4a2c2fa006c6/data)
- Commit: `93a4bd1e3f6d2fcdb8a826e036fe4a2c2fa006c6`
- License: Apache License 2.0 ([LICENSE](LICENSE))

## Local layout

The plugin's skills are installed in the shared `.claude/skills/` directory,
which Claude Code and GitHub Copilot both discover: `analyze`, `build-dashboard`,
`create-viz`, `data-context-extractor`, `data-visualization`, `explore-data`,
`sql-queries`, `statistical-analysis`, `validate-data`, and `write-query`.
This folder holds the plugin's README, connector guide, manifest, and license.

## Modifications

- The `CONNECTORS.md` link in six skills was changed from `../../CONNECTORS.md`
  to `../../plugins/data/CONNECTORS.md` to match this layout.
- The plugin's `.mcp.json` is kept as [mcp.example.json](mcp.example.json) and is
  not active. It references external services, and the Snowflake and Databricks
  entries have no URL. Add only the servers a project needs to the agent's MCP
  configuration, after reviewing their data access.
