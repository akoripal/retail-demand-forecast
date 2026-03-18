"""
Vertex AI Training Job Submitter
Packages the training pipeline and submits it to Vertex AI.
"""

from google.cloud import aiplatform

PROJECT_ID = "retail-demand-forecast-490603"
REGION = "us-central1"
BUCKET = "gs://retail-demand-forecast-490603-data"
IMAGE_URI = f"gcr.io/{PROJECT_ID}/retail-demand-forecast:latest"

def submit_training_job():
    aiplatform.init(project=PROJECT_ID, location=REGION, staging_bucket=BUCKET)

    job = aiplatform.CustomContainerTrainingJob(
        display_name="retail-demand-forecast-lstm",
        container_uri=IMAGE_URI,
        command=["python", "-m", "src.training.trainer"],
    )

    print(f"Submitting training job to Vertex AI...")
    print(f"Project: {PROJECT_ID}")
    print(f"Region: {REGION}")
    print(f"Image: {IMAGE_URI}")

    model = job.run(
        machine_type="n1-standard-4",
        replica_count=1,
        sync=True,
    )

    print(f"\nTraining job complete.")
    return job

if __name__ == "__main__":
    submit_training_job()
