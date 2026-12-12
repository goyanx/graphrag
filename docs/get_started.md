# Getting Started

⚠️ GraphRAG can consume a lot of LLM resources! We strongly recommend starting with the tutorial dataset here until you understand how the system works, and consider experimenting with fast/inexpensive models first before committing to a big indexing job.

## Requirements

[Python 3.10-3.12](https://www.python.org/downloads/)

The following is a simple end-to-end example for using GraphRAG on the command line after installing from [pypi](https://pypi.org/project/graphrag/).

It shows how to use the system to index some text, and then use the indexed data to answer questions about the documents.

## Install GraphRAG

To get started, create a project space and python virtual environment to install `graphrag`.

### Create Project Space

```bash
mkdir graphrag_quickstart
cd graphrag_quickstart
python -m venv .venv
```

### Activate Python Virtual Environment - Unix/MacOS

```bash
source .venv/bin/activate
```

### Activate Python Virtual Environment - Windows

```bash
.venv\Scripts\activate
```

### Install GraphRAG

```bash
python -m pip install graphrag
```

### Initialize GraphRAG

To initialize your workspace, first run the `graphrag init` command.

```sh
graphrag init
```

When prompted, specify the default chat and embedding models you would like to use in your config.

This will create two files, `.env` and `settings.yaml`, and a directory `input`, in the current directory.

- `input` Location of text files to process with `graphrag`.
- `.env` contains the environment variables required to run the GraphRAG pipeline. If you inspect the file, you'll see a single environment variable defined,
  `GRAPHRAG_API_KEY=<API_KEY>`. Replace `<API_KEY>` with your own OpenAI or Azure API key.
- `settings.yaml` contains the settings for the pipeline. You can modify this file to change the settings for the pipeline.

### Download Sample Text

Get a copy of A Christmas Carol by Charles Dickens from a trusted source:

```sh
curl https://www.gutenberg.org/cache/epub/24022/pg24022.txt -o ./input/book.txt
```

## Set Up Workspace Variables

`graphrag init` writes a local configuration. The chat default is `qwen2.5:14b-instruct-q4_K_M` and the embedding default is `nomic-embed-text`, both served by Ollama at `http://127.0.0.1:11434/v1`. The API key in `.env` is the placeholder `ollama`. You do not need an OpenAI account.

`GRAPHRAG_LOCAL_ONLY` defaults to `true`. A missing `api_base`, or a base on `api.openai.com`, Azure OpenAI, Anthropic, or another commercial host, fails before any request is sent. See [Local GraphRAG](local_deployment.md) for the hardware notes, Docker Compose stack, and MCP server.

Pull the models, add a `.txt` file under `input/`, then index:

```sh
ollama pull qwen2.5:14b-instruct-q4_K_M
ollama pull nomic-embed-text
graphrag index
```

### Using a paid API on purpose

Set `GRAPHRAG_LOCAL_ONLY=false` in the environment before indexing, then point `api_base` and `api_key` at that provider. Leaving the variable unset does not enable OpenAI. The default is to refuse the call.

### Using Azure OpenAI

In addition to setting your API key, Azure OpenAI users should set the variables below in the settings.yaml file. To find the appropriate sections, just search for the `models:` root configuration; you should see two sections, one for the default chat endpoint and one for the default embeddings endpoint. Here is an example of what to add to the chat model config:

```yaml
type: chat
model_provider: azure
model: gpt-4.1
azure_deployment_name: <AZURE_DEPLOYMENT_NAME>
api_base: https://<instance>.openai.azure.com
api_version: 2024-02-15-preview # You can customize this for other versions
```

#### Using Managed Auth on Azure

To use managed auth, edit the auth_method in your model config and remove the api_key line:

```yaml
auth_method: azure_managed_identity # Default auth_method is api_key
```

You will also need to log in with [az login](https://learn.microsoft.com/en-us/cli/azure/authenticate-azure-cli) and select the subscription with your endpoint.

## Index

Now we're ready to index!

```sh
graphrag index
```

![pipeline executing from the CLI](img/pipeline-running.png)

This process will usually take a few minutes to run. Once the pipeline is complete, you should see a new folder called `./output` with a series of parquet files.

# Query

Now let's ask some questions using this dataset.

Here is an example using Global search to ask a high-level question:

```sh
graphrag query "What are the top themes in this story?"
```

Here is an example using Local search to ask a more specific question about a particular character:

```sh
graphrag query \
"Who is Scrooge and what are his main relationships?" \
--method local
```

Please refer to [Query Engine](query/overview.md) docs for detailed information about how to leverage our Local and Global search mechanisms for extracting meaningful insights from data after the Indexer has wrapped up execution.

# Going Deeper

- For more details about configuring GraphRAG, see the [configuration documentation](config/overview.md).
- To learn more about Initialization, refer to the [Initialization documentation](config/init.md).
- For more details about using the CLI, refer to the [CLI documentation](cli.md).
- Check out our [visualization guide](visualization_guide.md) for a more interactive experience in debugging and exploring the knowledge graph.
