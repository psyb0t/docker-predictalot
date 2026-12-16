# Documentation site

Run `make docs-build` from the repository root. This checks the schema against
FastAPI, builds the Python client, and renders the guides and REST reference to
`website/build/`. Preview with `make docs-serve`.

Edit guides in [docs](https://github.com/psyb0t/docker-predictalot/tree/main/docs).
When an HTTP route or schema changes, run `make docs-schema` and review the
changes to the exported OpenAPI document. Docusaurus and the Python generator
read that same file. The Documentation workflow deploys the site through GitHub
Actions.
