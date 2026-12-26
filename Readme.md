
# Policy assistant

A Streamlit RAG app that answers questions using the insurance policy PDFs in
`policies/`. It uses the Anthropic API for answers and downloads the
sentence-transformers embedding model when the app starts.

## Build and run with Docker

Install and start Docker Desktop, then run these commands from the project
directory.

1. Create a `.env` file next to `app.py` with your Anthropic key:

   ```text
   ANTHROPIC_API_KEY=your-anthropic-api-key
   ```

   Keep this file private. It is excluded from the Docker build context and
   should not be committed.

2. Build the image:

   ```sh
   docker build -t policy-assistant:latest .
   ```

3. Start the app:

   ```sh
   docker run --rm -p 8501:8501 --env-file .env policy-assistant:latest
   ```

4. Open <http://localhost:8501>. The first start downloads the embedding model,
   so it needs internet access and can take longer than subsequent starts.

## Push the image to Docker Hub

Replace `dockerhub-username` below with your Docker Hub username.

1. Sign in to Docker Hub from the command line:

   ```sh
   docker login --username dockerhub-username
   ```

   Enter your Docker Hub password or access token when prompted.

2. Tag the image with your Docker Hub repository name:

   ```sh
   docker tag policy-assistant:latest dockerhub-username/policy-assistant:latest
   ```

3. Push it:

   ```sh
   docker push dockerhub-username/policy-assistant:latest
   ```

On another machine, pull and run the image, supplying that machine's own `.env`
file at runtime:

```sh
docker pull dockerhub-username/policy-assistant:latest
docker run --rm -p 8501:8501 --env-file .env dockerhub-username/policy-assistant:latest
```

Do not put API keys in the Dockerfile, image, or Docker Hub repository. Keep
the `.env` file local and provide it only when running the container.
