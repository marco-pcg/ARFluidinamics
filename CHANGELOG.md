# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Project foundation files (`.gitignore`, `pyproject.toml`, `LICENSE`)
- Development dependencies (`requirements-dev.txt`)
- Environment configuration example (`.env.example`)
- This changelog file

### Changed
- Nothing yet

### Deprecated
- Nothing yet

### Removed
- Nothing yet

### Fixed
- Nothing yet

### Security
- Nothing yet

---

## [1.0.0] - 2024-XX-XX

### Added
- Initial release
- SPH (Smoothed Particle Hydrodynamics) fluid simulation engine
- 3D particle physics with GPU acceleration via Taichi
- Hand tracking using MediaPipe
- Interactive cube container controlled by hand gestures
- Pinch gesture for scaling
- Palm rotation for gravity direction
- Real-time webcam integration
- Configurable simulation parameters via JSON
- 2D and 3D simulation modes

### Technical Details
- Poly6 kernel for density estimation
- Spiky kernel for pressure force
- Viscosity kernel for fluid behavior
- Support for CUDA, Vulkan, and CPU backends
