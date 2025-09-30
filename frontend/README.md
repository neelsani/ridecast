# 🚗 RideCast Frontend

React-based web interface for the RideCast ML prediction system.

## 🌟 Features

- **Interactive Prediction Forms**: Easy-to-use forms for cancellation and demand predictions
- **Real-time Results**: Instant API integration with live predictions
- **Professional UI**: Modern design with gradients, animations, and responsive layout
- **Mobile Responsive**: Works seamlessly on desktop, tablet, and mobile devices
- **Error Handling**: Graceful error handling with user-friendly messages

## 🛠️ Tech Stack

- **React 18**: Modern functional components with hooks
- **CSS3**: Custom styling with gradients, flexbox, and animations
- **Fetch API**: Direct REST API integration
- **Responsive Design**: Mobile-first approach

## 🚀 Development

### Prerequisites

- Node.js 18+
- npm or yarn

### Local Development

```bash
# Install dependencies
npm install

# Start development server
npm start

# Access at http://localhost:3000
```

### Build for Production

```bash
# Create optimized production build
npm run build

# Output in build/ directory
```

## 🐳 Container Deployment

The frontend is containerized with nginx for production deployment:

```bash
# Build container (from project root)
podman build -t ridecast-frontend -f Dockerfile.frontend .

# Run container
podman run -d --name ridecast-frontend -p 3000:80 ridecast-frontend
```

## 📱 Components

### Main App (`App.js`)

- Complete single-page application
- Handles all prediction forms and results
- Manages API communication and state

### Styling (`index.css`)

- Modern CSS with custom properties
- Responsive design breakpoints
- Professional color scheme and typography

## 🔌 API Integration

The frontend connects to the FastAPI backend:

```javascript
const API_BASE_URL = "http://localhost:8000";

// Example API call
const response = await fetch(`${API_BASE_URL}/predict/cancellation`, {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
  },
  body: JSON.stringify(formData),
});
```

## 🎨 UI Features

- **Form Validation**: Client-side validation with helpful error messages
- **Loading States**: Visual feedback during API calls
- **Results Display**: Clear, formatted prediction results
- **Responsive Layout**: Adapts to all screen sizes
- **Professional Styling**: Gradient backgrounds, hover effects, smooth transitions

## 📦 Project Structure

```
frontend/
├── public/
│   └── index.html          # HTML template
├── src/
│   ├── App.js             # Main React component
│   ├── index.js           # React app entry point
│   └── index.css          # Global styles
└── package.json           # Dependencies and scripts
```

## 🔧 Configuration

### Environment Variables

For production deployment, set:

```bash
REACT_APP_API_URL=https://your-backend-api.com
```

### API Base URL

Update the API URL in `App.js` for production:

```javascript
const API_BASE_URL = process.env.REACT_APP_API_URL || "http://localhost:8000";
```

## 🚀 Deployment Options

### Static Hosting (Recommended)

- **Vercel**: `npx vercel` in frontend directory
- **Netlify**: Drag and drop `build/` folder
- **GitHub Pages**: Use `gh-pages` package

### Container Deployment

- **Railway**: Deploy with Dockerfile.frontend
- **Google Cloud Run**: Container-based deployment
- **AWS ECS**: Production container orchestration

## 📱 Mobile Experience

The frontend is optimized for mobile with:

- Touch-friendly form inputs
- Responsive breakpoints
- Fast loading performance
- Readable typography on small screens

## 🎯 Future Enhancements

Potential improvements:

- [ ] Dark mode toggle
- [ ] Form data persistence
- [ ] Historical predictions view
- [ ] Data visualization charts
- [ ] Progressive Web App (PWA) features

## 🤝 Contributing

1. Make changes to components in `src/`
2. Test locally with `npm start`
3. Build with `npm run build` to verify production build
4. Test containerized version with `podman build`

---

Built with ❤️ using React and modern web technologies.
