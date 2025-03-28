#!/usr/bin/env python3
"""
Example script demonstrating how to use the SmartPathAI API
"""

import requests
import json
import os

# API base URL
BASE_URL = "http://localhost:8000"

def upload_and_process_pdf(pdf_path):
    """
    Upload a PDF file to be processed by the API
    """
    if not os.path.exists(pdf_path):
        print(f"Error: File {pdf_path} does not exist")
        return None
    
    # Prepare the file for upload
    files = {"file": open(pdf_path, "rb")}
    
    # Make the POST request
    print(f"Uploading and processing {pdf_path}...")
    response = requests.post(f"{BASE_URL}/process-pdf", files=files)
    
    # Close the file
    files["file"].close()
    
    if response.status_code == 200:
        result = response.json()
        print(f"Success! {result['processed_chunks']} chunks processed out of {result['total_chunks']}")
        return result
    else:
        print(f"Error: {response.status_code}")
        print(response.text)
        return None

def view_knowledge_graph():
    """
    Retrieve the current state of the knowledge graph
    """
    print("Retrieving knowledge graph...")
    response = requests.get(f"{BASE_URL}/view-graph")
    
    if response.status_code == 200:
        result = response.json()
        print(f"Success! Retrieved knowledge graph with {len(result['graph']['relationships'])} relationships")
        
        # Save the graph to a file for easier viewing
        with open("knowledge_graph.json", "w") as f:
            json.dump(result, f, indent=2)
        
        print("Graph saved to knowledge_graph.json")
        return result
    else:
        print(f"Error: {response.status_code}")
        print(response.text)
        return None

if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python example_usage.py <action> [pdf_path]")
        print("Actions: upload, view")
        sys.exit(1)
    
    action = sys.argv[1]
    
    if action == "upload":
        if len(sys.argv) < 3:
            print("Error: Please provide a PDF file path")
            print("Usage: python example_usage.py upload <pdf_path>")
            sys.exit(1)
        
        pdf_path = sys.argv[2]
        upload_and_process_pdf(pdf_path)
    
    elif action == "view":
        view_knowledge_graph()
    
    else:
        print(f"Error: Unknown action '{action}'")
        print("Available actions: upload, view")
        sys.exit(1) 