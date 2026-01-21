<p align="center">
   <img src="https://res.cloudinary.com/dphleqb5t/image/upload/v1768963191/numcpy/NuMCPy-logo_wjv2is.svg" width="372" alt="NuMCPy"  />             
</p>

# NuMCPy -> NumPy Calculation Engine (MCP Server)

A secure and efficient calculation engine using NumPy, exposed as an MCP (Model-Controller-Presenter) server. This project provides a robust backend service for performing numerical computations with NumPy, offering a secure way to evaluate mathematical expressions and array operations through a well-defined API.

## ✨ Features

- **Secure Expression Evaluation**: Whitelisted operations for safe execution
- **MCP Protocol**: Standardized service discovery and communication
- **NumPy Integration**: Full support for NumPy's mathematical functions and array operations
- **Type Safety**: Request/response validation with Pydantic models
- **Batch Processing**: Execute multiple operations in a single request with result references
- **Flexible Responses**: Configurable detail level with the `details` parameter
- **RESTful API**: Easy integration with any client application

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip (Python package manager)

### Installation

1. **Clone the repository**:
   
2. **Set up a virtual environment**:
   ```bash
   # Create and activate a virtual environment
   python -m venv venv
   .\venv\Scripts\activate  # On Windows
   # source venv/bin/activate  # On macOS/Linux
   ```

3. **Install dependencies**:
   ```bash
   # Install the package in development mode with all dependencies
   pip install -e ".[dev]"
   ```

## 🏃‍♂️ Running the Development Server

To start the development server with hot-reload:

```bash
uvicorn numcpy.app:app --reload
```

The server will be available at `http://localhost:8000` by default.

## 🚀 Deployment

### Production Deployment

For production deployment, it's recommended to use a production-grade ASGI server like Uvicorn with Gunicorn:

1. Install production dependencies:
   ```bash
   pip install gunicorn uvicorn[standard]
   ```

2. Run the server with Gunicorn:
   ```bash
   gunicorn -w 4 -k uvicorn.workers.UvicornWorker numcpy.server:app
   ```

## 🧪 Testing

Run the test suite with:

```bash
pytest
```

For test coverage report:

```bash
pytest --cov=numcpy tests/
```

## 🤝 Contributing

We welcome contributions from the community! Here's how you can help:

1. Fork the repository
2. Create a new branch for your feature or bugfix
3. Make your changes and add tests
4. Ensure all tests pass
5. Submit a pull request with a clear description of your changes

### Development Setup

1. Install pre-commit hooks for code quality:
   ```bash
   pre-commit install
   ```

2. Make sure your code passes all pre-commit checks before committing.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📚 Documentation

For detailed API documentation and usage examples, please refer to the [GUIDE.md](GUIDE.md) file.

#### 🌟 You’re the superstar of our show! Thanks for lighting up our repository with your presence. We hope you enjoy exploring our code as much as we enjoyed writing it.

<p align="center">
<a href="https://github.com/JulianCallejas">
  <img src="https://res.cloudinary.com/dphleqb5t/image/upload/v1740784502/github-jc-develop/JC-LOGO-Horizontal-170-50-thin-github_uu3b5n.svg" width="170" alt="{ jc - develop }"  /> 
</a>
</p>