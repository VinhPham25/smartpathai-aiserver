# Document AI Setup

This project uses Google Document AI to extract handwritten text from PDFs.

## 1. Download the service account key

Download the JSON key for the `docai-backend` service account from the Google Cloud Console.

## 2. Place the key locally

Create the folder:

smartpathai-aiserver/keys/

Put the JSON file inside:

smartpathai-aiserver/keys/<service-account>.json

This file should **not be committed to Git**.

## 3. Update `.env`

Add the following variables:

GOOGLE_APPLICATION_CREDENTIALS=keys/<service-account>.json
GCP_PROJECT_ID=<your-project-id>
GCP_LOCATION=us
DOCAI_PROCESSOR_ID=<processor-id>

## 4. Install dependencies

pip install google-cloud-documentai