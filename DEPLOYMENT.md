# 🚀 Deployment Guide - RideCast ML System

This guide covers all deployment options for the RideCast ML prediction system, from local development to production cloud deployment.

## 📋 Prerequisites

- **Podman** (or Docker) installed
- **Git** for cloning the repository
- **Internet connection** for container builds
- **8GB+ RAM** recommended for building containers

## 🏠 Local Development (Recommended)

### Quick Start

1. **Clone and enter directory**:

   ```bash
   git clone https://github.com/yourusername/ridecast.git
   cd ridecast
   ```

2. **Start all services**:

   ```bash
   ./start-podman.sh
   ```

3. **Access applications**:
   - Frontend: http://localhost:3000
   - Backend API: http://localhost:8000
   - API Docs: http://localhost:8000/docs

### Container Management

```bash
# View running containers
podman ps

# View logs
podman logs ridecast-backend
podman logs ridecast-frontend

# Stop services
podman stop ridecast-backend ridecast-frontend

# Remove containers
podman rm ridecast-backend ridecast-frontend

# Remove images (if needed)
podman rmi ridecast-backend ridecast-frontend

# Restart services
./start-podman.sh
```

### Development Workflow

1. **Make code changes** to backend (`api.py`, `inference.py`) or frontend (`frontend/src/`)
2. **Stop containers**: `podman stop ridecast-backend ridecast-frontend`
3. **Remove containers**: `podman rm ridecast-backend ridecast-frontend`
4. **Rebuild and restart**: `./start-podman.sh`

## 🐳 Docker Alternative

If you prefer Docker over Podman:

```bash
# Replace 'podman' with 'docker' in start-podman.sh
sed 's/podman/docker/g' start-podman.sh > start-docker.sh
chmod +x start-docker.sh
./start-docker.sh
```

## ☁️ Cloud Deployment

### 1. Railway.app (Recommended - Free Tier)

Railway provides excellent container support with automatic scaling:

1. **Prepare for deployment**:

   ```bash
   # Create railway.json
   echo '{
     "build": {
       "builder": "dockerfile",
       "dockerfilePath": "Dockerfile.api"
     },
     "deploy": {
       "startCommand": "uvicorn api:app --host 0.0.0.0 --port $PORT"
     }
   }' > railway.json
   ```

2. **Deploy backend**:

   - Push code to GitHub
   - Connect Railway to your repository
   - Select the backend service
   - Set environment variables if needed

3. **Deploy frontend**:
   - Create new service in Railway
   - Use `Dockerfile.frontend`
   - Set `PORT` environment variable to `80`

### 2. Google Cloud Run (Pay-as-you-go)

```bash
# Build and push backend
gcloud builds submit --tag gcr.io/YOUR_PROJECT/ridecast-backend -f Dockerfile.api .

# Deploy backend
gcloud run deploy ridecast-backend \
  --image gcr.io/YOUR_PROJECT/ridecast-backend \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated

# Build and push frontend
gcloud builds submit --tag gcr.io/YOUR_PROJECT/ridecast-frontend -f Dockerfile.frontend .

# Deploy frontend
gcloud run deploy ridecast-frontend \
  --image gcr.io/YOUR_PROJECT/ridecast-frontend \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated
```

### 3. Render.com (Free Tier Available)

1. **Backend deployment**:

   - Connect GitHub repository
   - Choose "Web Service"
   - Set build command: `pip install -r requirements-api.txt`
   - Set start command: `uvicorn api:app --host 0.0.0.0 --port $PORT`

2. **Frontend deployment**:
   - Create new "Static Site" service
   - Set build command: `cd frontend && npm install && npm run build`
   - Set publish directory: `frontend/build`

### 4. Vercel (Frontend Only - Free)

Perfect for deploying just the React frontend:

```bash
cd frontend
npx vercel
```

Update the API base URL in your React app to point to your backend service.

### 5. Azure Container Instances

```bash
# Create resource group
az group create --name ridecast-rg --location eastus

# Deploy backend
az container create \
  --resource-group ridecast-rg \
  --name ridecast-backend \
  --image ridecast-backend \
  --dns-name-label ridecast-api \
  --ports 8000

# Deploy frontend
az container create \
  --resource-group ridecast-rg \
  --name ridecast-frontend \
  --image ridecast-frontend \
  --dns-name-label ridecast-app \
  --ports 80
```

## 🎛️ Configuration

### Environment Variables

**Backend (`api.py`):**

- `PORT`: Server port (default: 8000)
- `HOST`: Server host (default: 0.0.0.0)
- `LOG_LEVEL`: Logging level (default: INFO)

**Frontend:**

- `REACT_APP_API_URL`: Backend API URL for production

### Production Configurations

**For production deployment, update:**

1. **CORS origins** in `api.py`:

   ```python
   app.add_middleware(
       CORSMiddleware,
       allow_origins=["https://your-frontend-domain.com"],  # Specific domain
       allow_credentials=True,
       allow_methods=["GET", "POST"],
       allow_headers=["*"],
   )
   ```

2. **API base URL** in React frontend:
   ```javascript
   const API_BASE_URL =
     process.env.REACT_APP_API_URL || "https://your-backend-api.com";
   ```

## 🔒 Security Considerations

### For Production:

1. **HTTPS Only**: Ensure both frontend and backend use HTTPS
2. **Environment Variables**: Store sensitive data in environment variables
3. **CORS Configuration**: Restrict CORS to specific domains
4. **Rate Limiting**: Consider adding rate limiting for API endpoints
5. **Container Security**: Use non-root users (already configured)

### Security Headers (Recommended)

Add to your reverse proxy or CDN:

```
Strict-Transport-Security: max-age=31536000; includeSubDomains
X-Content-Type-Options: nosniff
X-Frame-Options: DENY
X-XSS-Protection: 1; mode=block
```

## 📊 Monitoring & Logging

### Health Checks

The API includes health check endpoints:

- `GET /health` - Basic health status
- Response includes timestamp, model status, and version

### Logging

**View container logs:**

```bash
# Backend logs
podman logs -f ridecast-backend

# Frontend logs (nginx)
podman logs -f ridecast-frontend
```

**In production, configure log aggregation:**

- **Google Cloud**: Cloud Logging
- **AWS**: CloudWatch
- **Azure**: Monitor Logs
- **Railway**: Built-in logging dashboard

## 🚨 Troubleshooting

### Common Issues

**1. Containers not starting:**

```bash
# Check if ports are in use
lsof -i :3000
lsof -i :8000

# Remove existing containers
podman rm -f ridecast-backend ridecast-frontend
```

**2. Frontend can't reach backend:**

- Check CORS configuration
- Verify API URL in frontend code
- Ensure backend is accessible

**3. Model loading issues:**

- System automatically falls back to demo mode
- Check logs: `podman logs ridecast-backend`
- Verify model files exist in container

**4. Memory issues:**

```bash
# Check container resource usage
podman stats

# Limit container memory if needed
podman run --memory=1g --name ridecast-backend ...
```

### Performance Optimization

**1. Container optimization:**

- Use multi-stage builds (already implemented)
- Minimize image layers
- Use `.dockerignore` files

**2. Backend optimization:**

- Enable response compression
- Use async endpoints where possible
- Implement connection pooling

**3. Frontend optimization:**

- Enable static file compression
- Use CDN for static assets
- Implement caching headers

## 📈 Scaling

### Horizontal Scaling

**With Kubernetes:**

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ridecast-backend
spec:
  replicas: 3
  selector:
    matchLabels:
      app: ridecast-backend
  template:
    metadata:
      labels:
        app: ridecast-backend
    spec:
      containers:
        - name: backend
          image: ridecast-backend
          ports:
            - containerPort: 8000
```

**With Docker Swarm:**

```bash
docker service create \
  --name ridecast-backend \
  --replicas 3 \
  --publish 8000:8000 \
  ridecast-backend
```

### Load Balancing

Use a load balancer (nginx, HAProxy, or cloud load balancer) to distribute traffic across multiple backend instances.

## 🎯 Deployment Checklist

**Pre-deployment:**

- [ ] Code tested locally with `./start-podman.sh`
- [ ] Environment variables configured
- [ ] CORS settings updated for production domain
- [ ] Health checks working (`/health` endpoint)
- [ ] Frontend API URL updated

**Post-deployment:**

- [ ] Health checks passing
- [ ] Frontend loads correctly
- [ ] API endpoints working
- [ ] HTTPS certificates valid
- [ ] Monitoring configured
- [ ] Backup strategy in place

## 🆘 Support

- **GitHub Issues**: Report bugs or request features
- **Documentation**: Check `/docs` endpoint when backend is running
- **Community**: Join discussions in repository
- **Logs**: Always check container logs first for troubleshooting

---

This deployment guide ensures your RideCast ML system runs reliably in any environment from local development to production cloud platforms.
