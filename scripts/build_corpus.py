"""Build the Waypoint tool corpus (v1).

Generates 200 tools: 50 real (faithful reproductions), 100 synthetic,
50 hard-negative decoys. Deterministic via fixed seed — re-running produces
the same corpus.

Run: python scripts/build_corpus.py
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from waypoint.corpus.schema import Tool
from waypoint.corpus.loader import write_tools

SEED = 42
OUT_PATH = Path("data/corpus/tools_v1.jsonl")

# ---------------------------------------------------------------------------
# Layer 1: Real tools (50) — faithful reproductions of real MCP-style tools.
# Server names are real; descriptions follow the crash-course pattern.
# ---------------------------------------------------------------------------

REAL_TOOLS: list[dict] = [
    # GitHub (8)
    {"server": "github", "name": "create_issue", "domain": "code",
     "desc": "Create a new issue in a GitHub repository with title, body, and optional labels.",
     "params": {"repo": "string", "title": "string", "body": "string", "labels": "array"}},
    {"server": "github", "name": "search_issues", "domain": "code",
     "desc": "Search existing issues in a GitHub repository by keyword or filter.",
     "params": {"repo": "string", "query": "string", "state": "string"}},
    {"server": "github", "name": "list_pull_requests", "domain": "code",
     "desc": "List pull requests for a GitHub repository, optionally filtered by state.",
     "params": {"repo": "string", "state": "string"}},
    {"server": "github", "name": "create_pull_request", "domain": "code",
     "desc": "Create a new pull request from a branch into a target branch.",
     "params": {"repo": "string", "head": "string", "base": "string", "title": "string"}},
    {"server": "github", "name": "get_file_contents", "domain": "code",
     "desc": "Read the contents of a file from a GitHub repository.",
     "params": {"repo": "string", "path": "string", "ref": "string"}},
    {"server": "github", "name": "search_repositories", "domain": "code",
     "desc": "Search GitHub repositories by name, description, or topic.",
     "params": {"query": "string", "sort": "string"}},
    {"server": "github", "name": "create_branch", "domain": "code",
     "desc": "Create a new branch in a GitHub repository from a given ref.",
     "params": {"repo": "string", "branch": "string", "from_ref": "string"}},
    {"server": "github", "name": "add_comment", "domain": "code",
     "desc": "Add a comment to a GitHub issue or pull request.",
     "params": {"repo": "string", "issue_number": "integer", "body": "string"}},

    # GitLab (4)
    {"server": "gitlab", "name": "create_issue", "domain": "code",
     "desc": "Create a new issue in a GitLab project.",
     "params": {"project_id": "string", "title": "string", "description": "string"}},
    {"server": "gitlab", "name": "list_merge_requests", "domain": "code",
     "desc": "List merge requests for a GitLab project.",
     "params": {"project_id": "string", "state": "string"}},
    {"server": "gitlab", "name": "search_projects", "domain": "code",
     "desc": "Search GitLab projects by name or description.",
     "params": {"query": "string"}},
    {"server": "gitlab", "name": "get_pipeline_status", "domain": "code",
     "desc": "Get the status of the latest CI/CD pipeline for a GitLab project.",
     "params": {"project_id": "string"}},

    # Slack (4)
    {"server": "slack", "name": "send_message", "domain": "comms",
     "desc": "Send a message to a Slack channel or user.",
     "params": {"channel": "string", "text": "string"}},
    {"server": "slack", "name": "list_channels", "domain": "comms",
     "desc": "List public Slack channels in the workspace.",
     "params": {}},
    {"server": "slack", "name": "search_messages", "domain": "comms",
     "desc": "Search Slack messages by keyword.",
     "params": {"query": "string", "channel": "string"}},
    {"server": "slack", "name": "create_channel", "domain": "comms",
     "desc": "Create a new Slack channel.",
     "params": {"name": "string", "private": "boolean"}},

    # Gmail (4)
    {"server": "gmail", "name": "send_email", "domain": "comms",
     "desc": "Send an email message to one or more recipients.",
     "params": {"to": "array", "subject": "string", "body": "string"}},
    {"server": "gmail", "name": "search_emails", "domain": "comms",
     "desc": "Search Gmail messages by query string.",
     "params": {"query": "string", "max_results": "integer"}},
    {"server": "gmail", "name": "get_thread", "domain": "comms",
     "desc": "Retrieve a full Gmail thread by thread ID.",
     "params": {"thread_id": "string"}},
    {"server": "gmail", "name": "create_draft", "domain": "comms",
     "desc": "Create a Gmail draft without sending it.",
     "params": {"to": "array", "subject": "string", "body": "string"}},

    # Google Drive (4)
    {"server": "drive", "name": "upload_file", "domain": "files",
     "desc": "Upload a file to Google Drive.",
     "params": {"name": "string", "content": "string", "folder_id": "string"}},
    {"server": "drive", "name": "search_files", "domain": "files",
     "desc": "Search Google Drive files by name or content.",
     "params": {"query": "string"}},
    {"server": "drive", "name": "create_folder", "domain": "files",
     "desc": "Create a new folder in Google Drive.",
     "params": {"name": "string", "parent_id": "string"}},
    {"server": "drive", "name": "get_file_metadata", "domain": "files",
     "desc": "Get metadata for a Google Drive file (name, size, owners, modified time).",
     "params": {"file_id": "string"}},

    # Web search (3)
    {"server": "web", "name": "search_web", "domain": "search",
     "desc": "Search the general web for pages matching a query.",
     "params": {"query": "string", "num_results": "integer"}},
    {"server": "web", "name": "fetch_page", "domain": "search",
     "desc": "Fetch the raw content of a web page by URL.",
     "params": {"url": "string"}},
    {"server": "web", "name": "search_news", "domain": "search",
     "desc": "Search recent news articles by keyword.",
     "params": {"query": "string", "date_range": "string"}},

    # Research (3)
    {"server": "research", "name": "search_papers", "domain": "research",
     "desc": "Search academic research papers by topic, author, or keyword.",
     "params": {"query": "string", "limit": "integer"}},
    {"server": "research", "name": "get_paper_details", "domain": "research",
     "desc": "Retrieve full details and abstract for a research paper by ID.",
     "params": {"paper_id": "string"}},
    {"server": "research", "name": "cite_paper", "domain": "research",
     "desc": "Generate a formatted citation for a research paper.",
     "params": {"paper_id": "string", "style": "string"}},

    # Notion (3)
    {"server": "notion", "name": "create_page", "domain": "files",
     "desc": "Create a new page in a Notion database.",
     "params": {"database_id": "string", "properties": "object"}},
    {"server": "notion", "name": "search_pages", "domain": "files",
     "desc": "Search Notion pages by title or content.",
     "params": {"query": "string"}},
    {"server": "notion", "name": "update_page", "domain": "files",
     "desc": "Update properties or content of an existing Notion page.",
     "params": {"page_id": "string", "properties": "object"}},

    # Database (3)
    {"server": "postgres", "name": "query", "domain": "data",
     "desc": "Run a read-only SQL query against a PostgreSQL database.",
     "params": {"sql": "string"}},
    {"server": "postgres", "name": "list_tables", "domain": "data",
     "desc": "List all tables in the connected PostgreSQL database.",
     "params": {}},
    {"server": "postgres", "name": "describe_table", "domain": "data",
     "desc": "Return column names and types for a PostgreSQL table.",
     "params": {"table": "string"}},

    # Calendar (3)
    {"server": "calendar", "name": "create_event", "domain": "other",
     "desc": "Create a calendar event with title, start, and end times.",
     "params": {"title": "string", "start": "string", "end": "string"}},
    {"server": "calendar", "name": "list_events", "domain": "other",
     "desc": "List calendar events in a given time range.",
     "params": {"start": "string", "end": "string"}},
    {"server": "calendar", "name": "find_free_slots", "domain": "other",
     "desc": "Find free time slots in a calendar within a date range.",
     "params": {"date_range": "string", "duration_minutes": "integer"}},

    # Analytics (3)
    {"server": "analytics", "name": "run_report", "domain": "data",
     "desc": "Run a saved analytics report and return its results.",
     "params": {"report_id": "string", "date_range": "string"}},
    {"server": "analytics", "name": "list_reports", "domain": "data",
     "desc": "List available saved analytics reports.",
     "params": {}},
    {"server": "analytics", "name": "get_metric", "domain": "data",
     "desc": "Get a single metric value over a date range.",
     "params": {"metric": "string", "date_range": "string"}},

    # Filesystem (3)
    {"server": "filesystem", "name": "read_file", "domain": "files",
     "desc": "Read the contents of a local file.",
     "params": {"path": "string"}},
    {"server": "filesystem", "name": "write_file", "domain": "files",
     "desc": "Write content to a local file, creating it if needed.",
     "params": {"path": "string", "content": "string"}},
    {"server": "filesystem", "name": "list_directory", "domain": "files",
     "desc": "List the entries in a local directory.",
     "params": {"path": "string"}},
]

# Pad real layer to exactly 50 with additional plausible tools
REAL_TOOLS += [
    {"server": "github", "name": "list_commits", "domain": "code",
     "desc": "List recent commits on a GitHub branch.",
     "params": {"repo": "string", "branch": "string", "limit": "integer"}},
    {"server": "slack", "name": "add_reaction", "domain": "comms",
     "desc": "Add an emoji reaction to a Slack message.",
     "params": {"channel": "string", "timestamp": "string", "emoji": "string"}},
    {"server": "gmail", "name": "list_labels", "domain": "comms",
     "desc": "List all Gmail labels in the mailbox.",
     "params": {}},
    {"server": "drive", "name": "share_file", "domain": "files",
     "desc": "Share a Google Drive file with specified users or make it public.",
     "params": {"file_id": "string", "role": "string", "email": "string"}},
    {"server": "web", "name": "extract_links", "domain": "search",
     "desc": "Extract all links from a web page.",
     "params": {"url": "string"}},
    {"server": "notion", "name": "get_database", "domain": "files",
     "desc": "Retrieve the schema and properties of a Notion database.",
     "params": {"database_id": "string"}},
    {"server": "postgres", "name": "explain_query", "domain": "data",
     "desc": "Return the EXPLAIN plan for a SQL query without executing it.",
     "params": {"sql": "string"}},
    {"server": "calendar", "name": "delete_event", "domain": "other",
     "desc": "Delete a calendar event by its ID.",
     "params": {"event_id": "string"}},
]

# ---------------------------------------------------------------------------
# Layer 2: Synthetic tools (100) — generated to cover domains and
# hard-negative pairs. Each has plausible descriptions and schemas.
# ---------------------------------------------------------------------------

SYNTHETIC_TEMPLATES: list[dict] = [
    # Search domain (20)
    {"server": "algolia", "name": "search_index", "domain": "search",
     "desc": "Search an Algolia index for records matching a query.",
     "params": {"index": "string", "query": "string", "limit": "integer"}},
    {"server": "elasticsearch", "name": "search_documents", "domain": "search",
     "desc": "Full-text search across documents in an Elasticsearch index.",
     "params": {"index": "string", "query": "string"}},
    {"server": "brave", "name": "web_search", "domain": "search",
     "desc": "Search the web using the Brave search API.",
     "params": {"query": "string", "count": "integer"}},
    {"server": "bing", "name": "search", "domain": "search",
     "desc": "Search the web using Microsoft Bing.",
     "params": {"query": "string"}},
    {"server": "arxiv", "name": "search", "domain": "research",
     "desc": "Search arXiv for preprints and research papers.",
     "params": {"query": "string", "max_results": "integer"}},
    {"server": "pubmed", "name": "search", "domain": "research",
     "desc": "Search PubMed for biomedical research articles.",
     "params": {"query": "string", "retmax": "integer"}},
    {"server": "semantic_scholar", "name": "search_papers", "domain": "research",
     "desc": "Search Semantic Scholar for academic papers.",
     "params": {"query": "string", "limit": "integer"}},
    {"server": "youtube", "name": "search_videos", "domain": "search",
     "desc": "Search YouTube for videos matching a query.",
     "params": {"query": "string", "max_results": "integer"}},
    {"server": "reddit", "name": "search_posts", "domain": "search",
     "desc": "Search Reddit posts by keyword across subreddits.",
     "params": {"query": "string", "subreddit": "string"}},
    {"server": "twitter", "name": "search_tweets", "domain": "search",
     "desc": "Search Twitter/X for tweets matching a query.",
     "params": {"query": "string", "max_results": "integer"}},
    {"server": "duckduckgo", "name": "search", "domain": "search",
     "desc": "Search DuckDuckGo for web results.",
     "params": {"query": "string"}},
    {"server": "wikipedia", "name": "search", "domain": "search",
     "desc": "Search Wikipedia for articles matching a query.",
     "params": {"query": "string", "language": "string"}},
    {"server": "stackoverflow", "name": "search_questions", "domain": "search",
     "desc": "Search Stack Overflow questions by keyword.",
     "params": {"query": "string", "tagged": "string"}},
    {"server": "newsapi", "name": "get_everything", "domain": "search",
     "desc": "Search recent news articles across many sources.",
     "params": {"query": "string", "from": "string"}},
    {"server": "producthunt", "name": "search", "domain": "search",
     "desc": "Search Product Hunt for products matching a query.",
     "params": {"query": "string"}},
    {"server": "hackernews", "name": "search", "domain": "search",
     "desc": "Search Hacker News stories and comments by keyword.",
     "params": {"query": "string"}},
    {"server": "imdb", "name": "search_movies", "domain": "search",
     "desc": "Search IMDB for movies by title or keyword.",
     "params": {"query": "string"}},
    {"server": "spotify", "name": "search_tracks", "domain": "search",
     "desc": "Search Spotify for music tracks by title or artist.",
     "params": {"query": "string"}},
    {"server": "openlibrary", "name": "search_books", "domain": "research",
     "desc": "Search Open Library for books by title or author.",
     "params": {"query": "string"}},
    {"server": "crossref", "name": "search_works", "domain": "research",
     "desc": "Search Crossref for scholarly works and DOIs.",
     "params": {"query": "string"}},

    # Comms domain (15)
    {"server": "mattermost", "name": "post_message", "domain": "comms",
     "desc": "Post a message to a Mattermost channel.",
     "params": {"channel_id": "string", "message": "string"}},
    {"server": "telegram", "name": "send_message", "domain": "comms",
     "desc": "Send a Telegram message to a chat.",
     "params": {"chat_id": "string", "text": "string"}},
    {"server": "discord", "name": "send_message", "domain": "comms",
     "desc": "Send a message to a Discord channel.",
     "params": {"channel_id": "string", "content": "string"}},
    {"server": "whatsapp", "name": "send_message", "domain": "comms",
     "desc": "Send a WhatsApp message to a phone number.",
     "params": {"phone": "string", "text": "string"}},
    {"server": "teams", "name": "post_message", "domain": "comms",
     "desc": "Post a message to a Microsoft Teams channel.",
     "params": {"channel_id": "string", "content": "string"}},
    {"server": "email_smtp", "name": "send", "domain": "comms",
     "desc": "Send an email via SMTP.",
     "params": {"to": "string", "subject": "string", "body": "string"}},
    {"server": "outlook", "name": "send_email", "domain": "comms",
     "desc": "Send an email using Microsoft Outlook.",
     "params": {"to": "array", "subject": "string", "body": "string"}},
    {"server": "zoom", "name": "create_meeting", "domain": "comms",
     "desc": "Create a Zoom meeting with a scheduled time.",
     "params": {"topic": "string", "start_time": "string", "duration": "integer"}},
    {"server": "meet", "name": "create_link", "domain": "comms",
     "desc": "Create a Google Meet link for a meeting.",
     "params": {"title": "string"}},
    {"server": "twilio", "name": "send_sms", "domain": "comms",
     "desc": "Send an SMS message via Twilio.",
     "params": {"to": "string", "body": "string"}},
    {"server": "intercom", "name": "send_message", "domain": "comms",
     "desc": "Send a message to a customer in Intercom.",
     "params": {"user_id": "string", "body": "string"}},
    {"server": "zendesk", "name": "create_ticket", "domain": "comms",
     "desc": "Create a support ticket in Zendesk.",
     "params": {"subject": "string", "description": "string", "requester": "string"}},
    {"server": "freshdesk", "name": "create_ticket", "domain": "comms",
     "desc": "Create a support ticket in Freshdesk.",
     "params": {"subject": "string", "description": "string", "email": "string"}},
    {"server": "calendly", "name": "create_invite", "domain": "comms",
     "desc": "Create a Calendly scheduling invite.",
     "params": {"event_type": "string", "invitee_email": "string"}},
    {"server": "loom", "name": "share_video", "domain": "comms",
     "desc": "Share a Loom video via link.",
     "params": {"video_id": "string", "recipients": "array"}},

    # Code domain (15)
    {"server": "bitbucket", "name": "create_issue", "domain": "code",
     "desc": "Create a new issue in a Bitbucket repository.",
     "params": {"repo": "string", "title": "string", "description": "string"}},
    {"server": "jira", "name": "create_issue", "domain": "code",
     "desc": "Create a new Jira issue in a project.",
     "params": {"project": "string", "summary": "string", "type": "string"}},
    {"server": "linear", "name": "create_issue", "domain": "code",
     "desc": "Create a new issue in a Linear team.",
     "params": {"team_id": "string", "title": "string", "description": "string"}},
    {"server": "asana", "name": "create_task", "domain": "other",
     "desc": "Create a new Asana task in a project.",
     "params": {"project_id": "string", "name": "string", "notes": "string"}},
    {"server": "trello", "name": "create_card", "domain": "other",
     "desc": "Create a new card in a Trello list.",
     "params": {"list_id": "string", "name": "string", "desc": "string"}},
    {"server": "azure_devops", "name": "create_work_item", "domain": "code",
     "desc": "Create a work item in Azure DevOps.",
     "params": {"project": "string", "type": "string", "title": "string"}},
    {"server": "codecommit", "name": "create_repository", "domain": "code",
     "desc": "Create a new repository in AWS CodeCommit.",
     "params": {"name": "string", "description": "string"}},
    {"server": "gitea", "name": "create_issue", "domain": "code",
     "desc": "Create a new issue in a Gitea repository.",
     "params": {"repo": "string", "title": "string", "body": "string"}},
    {"server": "sourcehut", "name": "create_ticket", "domain": "code",
     "desc": "Create a ticket in a sourcehut tracker.",
     "params": {"tracker": "string", "subject": "string", "body": "string"}},
    {"server": "circleci", "name": "trigger_pipeline", "domain": "code",
     "desc": "Trigger a CircleCI pipeline for a project.",
     "params": {"project": "string", "branch": "string"}},
    {"server": "travis", "name": "trigger_build", "domain": "code",
     "desc": "Trigger a new Travis CI build for a repository.",
     "params": {"repo": "string", "branch": "string"}},
    {"server": "github_actions", "name": "dispatch_workflow", "domain": "code",
     "desc": "Trigger a GitHub Actions workflow by ID.",
     "params": {"repo": "string", "workflow_id": "string", "ref": "string"}},
    {"server": "jenkins", "name": "trigger_job", "domain": "code",
     "desc": "Trigger a Jenkins build job.",
     "params": {"job": "string"}},
    {"server": "sentry", "name": "create_issue", "domain": "code",
     "desc": "Create a new issue in Sentry.",
     "params": {"project": "string", "title": "string", "level": "string"}},
    {"server": "datadog", "name": "create_event", "domain": "code",
     "desc": "Post an event to Datadog.",
     "params": {"title": "string", "text": "string", "priority": "string"}},

    # Files domain (15)
    {"server": "dropbox", "name": "upload_file", "domain": "files",
     "desc": "Upload a file to Dropbox.",
     "params": {"path": "string", "content": "string"}},
    {"server": "box", "name": "upload_file", "domain": "files",
     "desc": "Upload a file to Box.",
     "params": {"folder_id": "string", "name": "string", "content": "string"}},
    {"server": "onedrive", "name": "upload_file", "domain": "files",
     "desc": "Upload a file to Microsoft OneDrive.",
     "params": {"path": "string", "content": "string"}},
    {"server": "s3", "name": "put_object", "domain": "files",
     "desc": "Upload an object to an AWS S3 bucket.",
     "params": {"bucket": "string", "key": "string", "body": "string"}},
    {"server": "gcs", "name": "upload_blob", "domain": "files",
     "desc": "Upload a blob to a Google Cloud Storage bucket.",
     "params": {"bucket": "string", "name": "string", "data": "string"}},
    {"server": "azure_blob", "name": "upload_blob", "domain": "files",
     "desc": "Upload a blob to Azure Blob Storage.",
     "params": {"container": "string", "name": "string", "data": "string"}},
    {"server": "confluence", "name": "create_page", "domain": "files",
     "desc": "Create a new page in Confluence.",
     "params": {"space": "string", "title": "string", "body": "string"}},
    {"server": "coda", "name": "create_row", "domain": "files",
     "desc": "Create a new row in a Coda table.",
     "params": {"doc_id": "string", "table_id": "string", "values": "object"}},
    {"server": "airtable", "name": "create_record", "domain": "files",
     "desc": "Create a new record in an Airtable base.",
     "params": {"base_id": "string", "table": "string", "fields": "object"}},
    {"server": "google_sheets", "name": "append_row", "domain": "files",
     "desc": "Append a row to a Google Sheet.",
     "params": {"spreadsheet_id": "string", "values": "array"}},
    {"server": "excel", "name": "write_cell", "domain": "files",
     "desc": "Write a value to a cell in an Excel workbook.",
     "params": {"path": "string", "sheet": "string", "cell": "string", "value": "string"}},
    {"server": "pdf", "name": "extract_text", "domain": "files",
     "desc": "Extract text from a PDF document.",
     "params": {"path": "string"}},
    {"server": "ocr", "name": "extract_text", "domain": "files",
     "desc": "Extract text from an image using OCR.",
     "params": {"path": "string", "language": "string"}},
    {"server": "cloudinary", "name": "upload_image", "domain": "files",
     "desc": "Upload an image to Cloudinary.",
     "params": {"file": "string", "public_id": "string"}},
    {"server": "imgix", "name": "render_image", "domain": "files",
     "desc": "Render a transformed image using Imgix.",
     "params": {"url": "string", "params": "object"}},

    # Data domain (15)
    {"server": "mysql", "name": "query", "domain": "data",
     "desc": "Run a read-only SQL query against a MySQL database.",
     "params": {"sql": "string"}},
    {"server": "sqlite", "name": "query", "domain": "data",
     "desc": "Run a read-only SQL query against a SQLite database.",
     "params": {"sql": "string", "path": "string"}},
    {"server": "mongodb", "name": "find", "domain": "data",
     "desc": "Query documents in a MongoDB collection.",
     "params": {"collection": "string", "filter": "object"}},
    {"server": "redis", "name": "get", "domain": "data",
     "desc": "Get a value from Redis by key.",
     "params": {"key": "string"}},
    {"server": "snowflake", "name": "query", "domain": "data",
     "desc": "Run a SQL query in Snowflake.",
     "params": {"warehouse": "string", "sql": "string"}},
    {"server": "bigquery", "name": "query", "domain": "data",
     "desc": "Run a standard SQL query in Google BigQuery.",
     "params": {"sql": "string"}},
    {"server": "redshift", "name": "query", "domain": "data",
     "desc": "Run a SQL query against Amazon Redshift.",
     "params": {"sql": "string"}},
    {"server": "databricks", "name": "query", "domain": "data",
     "desc": "Run a SQL query in a Databricks warehouse.",
     "params": {"sql": "string", "warehouse_id": "string"}},
    {"server": "clickhouse", "name": "query", "domain": "data",
     "desc": "Run a SQL query against ClickHouse.",
     "params": {"sql": "string"}},
    {"server": "dynamodb", "name": "get_item", "domain": "data",
     "desc": "Get an item from a DynamoDB table.",
     "params": {"table": "string", "key": "object"}},
    {"server": "firestore", "name": "get_document", "domain": "data",
     "desc": "Get a document from Firestore.",
     "params": {"collection": "string", "doc_id": "string"}},
    {"server": "neo4j", "name": "run_cypher", "domain": "data",
     "desc": "Run a Cypher query against a Neo4j graph.",
     "params": {"query": "string"}},
    {"server": "kafka", "name": "publish", "domain": "data",
     "desc": "Publish a message to a Kafka topic.",
     "params": {"topic": "string", "message": "string"}},
    {"server": "rabbitmq", "name": "publish", "domain": "data",
     "desc": "Publish a message to a RabbitMQ queue.",
     "params": {"queue": "string", "body": "string"}},
    {"server": "airflow", "name": "trigger_dag", "domain": "data",
     "desc": "Trigger an Airflow DAG run.",
     "params": {"dag_id": "string", "conf": "object"}},

    # Other domain (20)
    {"server": "stripe", "name": "create_payment", "domain": "other",
     "desc": "Create a payment intent in Stripe.",
     "params": {"amount": "integer", "currency": "string"}},
    {"server": "shopify", "name": "create_order", "domain": "other",
     "desc": "Create an order in a Shopify store.",
     "params": {"customer_id": "string", "items": "array"}},
    {"server": "salesforce", "name": "create_contact", "domain": "other",
     "desc": "Create a contact in Salesforce.",
     "params": {"first_name": "string", "last_name": "string", "email": "string"}},
    {"server": "hubspot", "name": "create_contact", "domain": "other",
     "desc": "Create a contact in HubSpot.",
     "params": {"email": "string", "first_name": "string", "last_name": "string"}},
    {"server": "pipedrive", "name": "create_deal", "domain": "other",
     "desc": "Create a deal in Pipedrive.",
     "params": {"title": "string", "value": "number"}},
    {"server": "zapier", "name": "trigger_zap", "domain": "other",
     "desc": "Trigger a Zapier Zap by webhook.",
     "params": {"zap_id": "string", "payload": "object"}},
    {"server": "make", "name": "trigger_scenario", "domain": "other",
     "desc": "Trigger a scenario in Make (Integromat).",
     "params": {"scenario_id": "string"}},
    {"server": "n8n", "name": "trigger_workflow", "domain": "other",
     "desc": "Trigger an n8n workflow.",
     "params": {"workflow_id": "string"}},
    {"server": "typeform", "name": "get_responses", "domain": "other",
     "desc": "Fetch responses from a Typeform form.",
     "params": {"form_id": "string"}},
    {"server": "surveymonkey", "name": "get_responses", "domain": "other",
     "desc": "Fetch responses from a SurveyMonkey survey.",
     "params": {"survey_id": "string"}},
    {"server": "google_forms", "name": "get_responses", "domain": "other",
     "desc": "Fetch responses from a Google Form.",
     "params": {"form_id": "string"}},
    {"server": "eventbrite", "name": "create_event", "domain": "other",
     "desc": "Create an event on Eventbrite.",
     "params": {"name": "string", "start": "string", "end": "string"}},
    {"server": "luma", "name": "create_event", "domain": "other",
     "desc": "Create an event on Luma.",
     "params": {"name": "string", "start_at": "string"}},
    {"server": "meetup", "name": "create_event", "domain": "other",
     "desc": "Create a Meetup event.",
     "params": {"group": "string", "name": "string", "time": "string"}},
    {"server": "quickbooks", "name": "create_invoice", "domain": "other",
     "desc": "Create an invoice in QuickBooks.",
     "params": {"customer_id": "string", "items": "array"}},
    {"server": "xero", "name": "create_invoice", "domain": "other",
     "desc": "Create an invoice in Xero.",
     "params": {"contact_id": "string", "items": "array"}},
    {"server": "wise", "name": "create_transfer", "domain": "other",
     "desc": "Create a money transfer via Wise.",
     "params": {"recipient_id": "string", "amount": "number", "currency": "string"}},
    {"server": "paypal", "name": "create_payment", "domain": "other",
     "desc": "Create a payment in PayPal.",
     "params": {"amount": "number", "currency": "string"}},
    {"server": "docusign", "name": "send_envelope", "domain": "other",
     "desc": "Send a DocuSign envelope for signature.",
     "params": {"template_id": "string", "recipients": "array"}},
    {"server": "hellosign", "name": "send_signature_request", "domain": "other",
     "desc": "Send a HelloSign signature request.",
     "params": {"template_id": "string", "signers": "array"}},
]

# ---------------------------------------------------------------------------
# Layer 3: Decoy tools (50) — semantically close to real/synthetic tools but
# functionally wrong. These are the hard negatives that make the benchmark
# meaningful.
# ---------------------------------------------------------------------------

DECOY_TOOLS: list[dict] = [
    # Decoys for github.create_issue — similar name, different purpose
    {"server": "github", "name": "create_issue_comment", "domain": "code",
     "desc": "Add a comment to an existing GitHub issue (not create a new issue).",
     "params": {"repo": "string", "issue_number": "integer", "body": "string"}},
    {"server": "github", "name": "create_issue_template", "domain": "code",
     "desc": "Create a reusable issue template for a GitHub repository.",
     "params": {"repo": "string", "name": "string", "template": "string"}},
    {"server": "github", "name": "close_issue", "domain": "code",
     "desc": "Close an existing GitHub issue.",
     "params": {"repo": "string", "issue_number": "integer"}},
    {"server": "github", "name": "list_issues", "domain": "code",
     "desc": "List issues in a GitHub repository (does not create issues).",
     "params": {"repo": "string", "state": "string"}},

    # Decoys for search_papers / search_web / search_news
    {"server": "research", "name": "search_paper_citations", "domain": "research",
     "desc": "Search for papers that cite a given paper (citation graph, not topic).",
     "params": {"paper_id": "string", "limit": "integer"}},
    {"server": "research", "name": "search_authors", "domain": "research",
     "desc": "Search for paper authors by name (not papers by topic).",
     "params": {"query": "string"}},
    {"server": "web", "name": "search_images", "domain": "search",
     "desc": "Search the web for images matching a query.",
     "params": {"query": "string"}},
    {"server": "web", "name": "search_products", "domain": "search",
     "desc": "Search e-commerce product listings by keyword.",
     "params": {"query": "string"}},
    {"server": "web", "name": "search_scholar", "domain": "search",
     "desc": "Search Google Scholar for papers (decoys search_papers).",
     "params": {"query": "string", "year": "integer"}},
    {"server": "news", "name": "search_archived_news", "domain": "search",
     "desc": "Search archived news articles older than one year.",
     "params": {"query": "string", "before": "string"}},

    # Decoys for send_email / send_message
    {"server": "gmail", "name": "send_email_draft", "domain": "comms",
     "desc": "Send an existing Gmail draft by draft ID (does not compose new email).",
     "params": {"draft_id": "string"}},
    {"server": "gmail", "name": "schedule_email", "domain": "comms",
     "desc": "Schedule an email to be sent at a future time (not send immediately).",
     "params": {"to": "array", "subject": "string", "body": "string", "send_at": "string"}},
    {"server": "slack", "name": "schedule_message", "domain": "comms",
     "desc": "Schedule a Slack message to be posted later.",
     "params": {"channel": "string", "text": "string", "post_at": "string"}},
    {"server": "slack", "name": "send_dm", "domain": "comms",
     "desc": "Send a direct message to a specific Slack user (not a channel).",
     "params": {"user_id": "string", "text": "string"}},
    {"server": "slack", "name": "send_ephemeral", "domain": "comms",
     "desc": "Send an ephemeral Slack message visible only to one user.",
     "params": {"channel": "string", "user": "string", "text": "string"}},

    # Decoys for drive.upload_file / files
    {"server": "drive", "name": "upload_from_url", "domain": "files",
     "desc": "Upload a file to Drive from a public URL (not from local content).",
     "params": {"url": "string", "name": "string"}},
    {"server": "drive", "name": "copy_file", "domain": "files",
     "desc": "Copy an existing Drive file to a new location.",
     "params": {"file_id": "string", "destination": "string"}},
    {"server": "drive", "name": "download_file", "domain": "files",
     "desc": "Download a Drive file to local storage.",
     "params": {"file_id": "string"}},
    {"server": "dropbox", "name": "upload_from_url", "domain": "files",
     "desc": "Upload a file to Dropbox from a URL.",
     "params": {"url": "string", "path": "string"}},
    {"server": "s3", "name": "copy_object", "domain": "files",
     "desc": "Copy an S3 object from one bucket/key to another.",
     "params": {"src_bucket": "string", "src_key": "string", "dst_bucket": "string", "dst_key": "string"}},

    # Decoys for postgres.query / database
    {"server": "postgres", "name": "query_write", "domain": "data",
     "desc": "Run a write (INSERT/UPDATE/DELETE) SQL statement against PostgreSQL.",
     "params": {"sql": "string"}},
    {"server": "postgres", "name": "query_schema", "domain": "data",
     "desc": "Inspect the PostgreSQL schema (not data).",
     "params": {}},
    {"server": "mysql", "name": "query_write", "domain": "data",
     "desc": "Run a write SQL statement against MySQL.",
     "params": {"sql": "string"}},
    {"server": "sqlite", "name": "query_write", "domain": "data",
     "desc": "Run a write SQL statement against SQLite.",
     "params": {"sql": "string", "path": "string"}},

    # Decoys for calendar
    {"server": "calendar", "name": "update_event", "domain": "other",
     "desc": "Update an existing calendar event (not create a new one).",
     "params": {"event_id": "string", "title": "string"}},
    {"server": "calendar", "name": "list_calendars", "domain": "other",
     "desc": "List the user's calendars (not events).",
     "params": {}},
    {"server": "calendar", "name": "find_event_conflicts", "domain": "other",
     "desc": "Find conflicting events for a proposed time.",
     "params": {"start": "string", "end": "string"}},

    # Decoys for notion / airtable
    {"server": "notion", "name": "create_page_from_template", "domain": "files",
     "desc": "Create a Notion page from an existing template (not blank).",
     "params": {"template_id": "string", "database_id": "string"}},
    {"server": "airtable", "name": "update_record", "domain": "files",
     "desc": "Update an existing Airtable record (not create).",
     "params": {"base_id": "string", "table": "string", "record_id": "string", "fields": "object"}},
    {"server": "airtable", "name": "delete_record", "domain": "files",
     "desc": "Delete an Airtable record by ID.",
     "params": {"base_id": "string", "table": "string", "record_id": "string"}},

    # Decoys for jira/linear/github issues (cross-server conflict)
    {"server": "jira", "name": "search_issues", "domain": "code",
     "desc": "Search Jira issues by JQL query.",
     "params": {"jql": "string"}},
    {"server": "linear", "name": "search_issues", "domain": "code",
     "desc": "Search Linear issues by title or description.",
     "params": {"query": "string", "team_id": "string"}},
    {"server": "asana", "name": "search_tasks", "domain": "other",
     "desc": "Search Asana tasks in a project.",
     "params": {"project_id": "string", "query": "string"}},
    {"server": "trello", "name": "search_cards", "domain": "other",
     "desc": "Search Trello cards by name.",
     "params": {"query": "string"}},

    # Decoys for analytics
    {"server": "analytics", "name": "create_report", "domain": "data",
     "desc": "Create a new saved analytics report (not run one).",
     "params": {"name": "string", "definition": "object"}},
    {"server": "analytics", "name": "export_report", "domain": "data",
     "desc": "Export an analytics report to CSV (does not return results directly).",
     "params": {"report_id": "string", "format": "string"}},
    {"server": "datadog", "name": "run_query", "domain": "data",
     "desc": "Run a Datadog metrics query (different from analytics.run_report).",
     "params": {"query": "string"}},

    # Decoys for filesystem
    {"server": "filesystem", "name": "read_file_metadata", "domain": "files",
     "desc": "Read metadata (size, mtime) of a local file, not its contents.",
     "params": {"path": "string"}},
    {"server": "filesystem", "name": "append_file", "domain": "files",
     "desc": "Append content to an existing local file (does not overwrite).",
     "params": {"path": "string", "content": "string"}},
    {"server": "filesystem", "name": "delete_file", "domain": "files",
     "desc": "Delete a local file.",
     "params": {"path": "string"}},

    # Decoys for research
    {"server": "research", "name": "download_paper", "domain": "research",
     "desc": "Download the full PDF of a paper by ID (does not search).",
     "params": {"paper_id": "string"}},
    {"server": "research", "name": "get_paper_citations", "domain": "research",
     "desc": "Get papers that cite a given paper (not search by topic).",
     "params": {"paper_id": "string"}},
    {"server": "arxiv", "name": "get_paper", "domain": "research",
     "desc": "Fetch an arXiv paper by its ID.",
     "params": {"arxiv_id": "string"}},
    {"server": "arxiv", "name": "search_authors", "domain": "research",
     "desc": "Search arXiv authors by name.",
     "params": {"query": "string"}},

         # Decoys for search_web (3)
    {"server": "web", "name": "search_web_images", "domain": "search",
     "desc": "Search the web for images matching a query (does not return web pages).",
     "params": {"query": "string"}},
    {"server": "web", "name": "search_web_news", "domain": "search",
     "desc": "Search the web for news articles only (not general pages).",
     "params": {"query": "string"}},
    {"server": "web", "name": "search_web_videos", "domain": "search",
     "desc": "Search the web for videos matching a query.",
     "params": {"query": "string"}},

    # Decoys for gitlab (3)
    {"server": "gitlab", "name": "search_merge_requests", "domain": "code",
     "desc": "Search GitLab merge requests by keyword (not issues).",
     "params": {"project_id": "string", "query": "string"}},
    {"server": "gitlab", "name": "search_issues", "domain": "code",
     "desc": "Search GitLab issues by keyword (does not create issues).",
     "params": {"project_id": "string", "query": "string"}},
    {"server": "gitlab", "name": "list_issues", "domain": "code",
     "desc": "List issues in a GitLab project.",
     "params": {"project_id": "string", "state": "string"}},
]


def _normalize_server(server: str) -> str:
    return server.replace("-", "_").lower()


def _make_tool(spec: dict, layer: str) -> Tool:
    server = _normalize_server(spec["server"])
    name = spec["name"]
    tool_id = f"{server}.{name}"
    # Build JSON Schema from params dict
    properties: dict[str, dict] = {}
    for param_name, param_type in spec.get("params", {}).items():
        if param_type == "string":
            properties[param_name] = {"type": "string"}
        elif param_type == "integer":
            properties[param_name] = {"type": "integer"}
        elif param_type == "number":
            properties[param_name] = {"type": "number"}
        elif param_type == "boolean":
            properties[param_name] = {"type": "boolean"}
        elif param_type == "array":
            properties[param_name] = {"type": "array"}
        elif param_type == "object":
            properties[param_name] = {"type": "object"}
        else:
            properties[param_name] = {"type": "string"}
    input_schema = {
        "type": "object",
        "properties": properties,
        "required": list(properties.keys()),  # all params required for simplicity
    }
    return Tool(
        tool_id=tool_id,
        server=server,
        name=name,
        description=spec["desc"],
        input_schema=input_schema,
        layer=layer,
        domain=spec.get("domain"),
    )


def build() -> list[Tool]:
    """Build the 200-tool corpus deterministically."""
    rng = random.Random(SEED)

    real_specs = REAL_TOOLS[:50]
    synthetic_specs = SYNTHETIC_TEMPLATES[:100]
    decoy_specs = DECOY_TOOLS[:50]

    assert len(real_specs) == 50, f"expected 50 real specs, got {len(real_specs)}"
    assert len(synthetic_specs) == 100, f"expected 100 synthetic specs, got {len(synthetic_specs)}"
    assert len(decoy_specs) == 50, f"expected 50 decoy specs, got {len(decoy_specs)}"

    tools: list[Tool] = []
    tools += [_make_tool(s, layer="real") for s in real_specs]
    tools += [_make_tool(s, layer="synthetic") for s in synthetic_specs]
    tools += [_make_tool(s, layer="decoy") for s in decoy_specs]

    # Deterministic shuffle
    rng.shuffle(tools)
    return tools


def main() -> None:
    tools = build()
    write_tools(OUT_PATH, tools)
    print(f"Wrote {len(tools)} tools to {OUT_PATH}")

    # Quick self-check
    from collections import Counter
    layers = Counter(t.layer for t in tools)
    domains = Counter(t.domain for t in tools)
    print(f"Layers:   {dict(layers)}")
    print(f"Domains:  {dict(domains)}")
    print(f"Unique:   {len({t.tool_id for t in tools})} / {len(tools)}")


if __name__ == "__main__":
    main()