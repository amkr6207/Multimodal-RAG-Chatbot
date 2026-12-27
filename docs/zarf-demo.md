# Zarf demo

This demo packages the chatbot image and deploys it to Kubernetes with Zarf. The app still needs network access to Groq and MongoDB Atlas. Package signing is not configured yet.

## Build and publish

```bash
docker build -t ghcr.io/amkr6207/multimodal-rag-chatbot:demo .
docker push ghcr.io/amkr6207/multimodal-rag-chatbot:demo
```

## Deploy

Run `zarf init` once per cluster. Create the app credentials in Kubernetes; do not commit them:

```bash
kubectl create namespace multimodal-rag-chatbot
kubectl -n multimodal-rag-chatbot create secret generic multimodal-rag-chatbot-secrets \
  --from-literal=GROQ_API_KEY='YOUR_GROQ_API_KEY' \
  --from-literal=MONGODB_ATLAS_CLUSTER_URI='YOUR_MONGODB_URI'

zarf package create . --confirm
zarf package deploy zarf-package-multimodal-rag-chatbot-amd64-0.1.0-demo.1.tar.zst --confirm
kubectl -n multimodal-rag-chatbot port-forward service/multimodal-rag-chatbot 8501:8501
```

Open http://localhost:8501. If the pod reports `FailedToRetrieveImagePullSecret`, copy Zarf's registry credentials into the app namespace, then remove and redeploy the package:

```bash
kubectl -n zarf get secret private-registry -o jsonpath='{.data.\.dockerconfigjson}' | base64 -d | kubectl -n multimodal-rag-chatbot create secret generic private-registry --type=kubernetes.io/dockerconfigjson --from-file=.dockerconfigjson=/dev/stdin
zarf package remove multimodal-rag-chatbot --confirm
zarf package deploy zarf-package-multimodal-rag-chatbot-amd64-0.1.0-demo.1.tar.zst --confirm
```
