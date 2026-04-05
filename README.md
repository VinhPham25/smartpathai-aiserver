# SmartPathAI Knowledge Graph Generator

SmartPathAI is a tool that processes academic PDF documents, extracts knowledge, and creates a graph database representation that captures concepts and their relationships.

## Project Overview

This application takes academic PDFs as input, processes them using natural language processing techniques, and builds a knowledge graph in Neo4j. The system uses OpenAI's GPT-4 to analyze the text and generate Cypher queries that create nodes and relationships in the graph database.

### Key Features

- PDF text extraction and processing
- Knowledge extraction using GPT-4
- Neo4j graph database integration
- REST API for uploading PDFs and viewing the graph

## Prerequisites

- Python 3.8 or higher
- Neo4j database (local or cloud instance)
- OpenAI API key
- Required Python packages (see requirements.txt)

## Installation

1. Clone the repository:
   ```
   git clone <repository-url>
   ```

2. Install the required Python packages:
   ```
   pip install -r requirements.txt
   ```
   If you run into a build error while installation `pandas` or `pillow`, [run the debug steps found here](DEBUG.md).

3. Create a `.env` file in the root directory with the following variables:
   ```
   OPENAI_API_KEY=your_openai_api_key
   OPENAI_BASE_URL=https://api.openai.com/v1
   NEO4J_URI=your_neo4j_uri
   NEO4J_USERNAME=your_neo4j_username
   NEO4J_PASSWORD=your_neo4j_password
   ```

   **Important Notes for Neo4j Aura:**
   - Use `neo4j+ssc://` instead of `neo4j+s://` in your URI to avoid SSL certificate issues
   - For Neo4j Aura, your username should be your instance ID (not "neo4j")
   - Example for Aura:
     ```
     NEO4J_URI=neo4j+ssc://your-instance-id.databases.neo4j.io
     NEO4J_USERNAME=your-instance-id
     NEO4J_PASSWORD=your_generated_password
     ```

   A template file named `.env.example` is provided for your convenience. You can copy it and replace the placeholder values:
   ```
   cp .env.example .env
   # Then edit the .env file with your actual credentials
   ```

## Running the Application

1. Start the FastAPI server:
   ```
   uvicorn api:app --reload
   ```

2. The server will be available at `http://localhost:8000`

## API Endpoints

### Upload and Process a PDF

**POST** `/process-pdf`

Upload a PDF file to be processed and stored in the knowledge graph.

Example using curl:
```bash
curl --request POST \
  --url http://localhost:8000/process-pdf \
  --header 'Content-Type: multipart/form-data' \
  --form file=@file_name.pdf
```

### View the Knowledge Graph

**GET** `/view-graph`

Retrieve the current state of the knowledge graph.

Example using curl:
```bash
curl http://localhost:8000/view-graph
```
/Users/vinhpham/Downloads/ma1554f25_Exam1A.pdf
## Example Script

For convenience, an example Python script (`example_usage.py`) is provided to demonstrate how to use the API:

1. To upload and process a PDF:
   ```
   python example_usage.py upload path/to/your/document.pdf
   ```

2. To view the knowledge graph:
   ```
   python example_usage.py view
   ```

The script will save the knowledge graph to a file named `knowledge_graph.json` for easier viewing.

## How It Works

1. When a PDF is uploaded, the system:
   - Extracts text from the PDF
   - Splits the text into manageable chunks
   - Processes each chunk using GPT-4 to generate Cypher queries
   - Executes the Cypher queries to create nodes and relationships in Neo4j

2. The knowledge graph can then be visualized or queried to explore the concepts and relationships extracted from the PDF.

## Troubleshooting

- Ensure your OpenAI API key is valid and has sufficient credits
- Check that your Neo4j database is running and accessible
- Verify that the environment variables in your `.env` file are correctly set
- If facing issues with PDF processing, ensure the PDF is not encrypted and contains extractable text

### Common Neo4j Issues

**"Unable to retrieve routing information" error:**
- Change your URI from `neo4j+s://` to `neo4j+ssc://` to bypass SSL certificate verification
- For Neo4j Aura, ensure your username is your instance ID, not "neo4j"
- Check that your Neo4j Aura instance is running and not paused

**Authentication errors:**
- Verify your Neo4j credentials are correct
- For Aura, use your instance ID as the username
- Ensure your password hasn't expired

## Example Usage

1. Start the application
2. Upload an academic PDF (like a textbook chapter)
3. Wait for processing to complete
4. Access the `/view-graph` endpoint to see the extracted knowledge graph
5. Use the graph to explore relationships between concepts

## Limitations

- The quality of the knowledge graph depends on the clarity of the source PDF
- Processing large PDFs may take time and consume API credits
- Complex diagrams and mathematical notations might not be accurately captured

## Future Improvements

- Add authentication for API endpoints
- Implement batch processing for multiple documents
- Enhance the graph visualization capabilities
- Add query functionality to explore specific concepts 
