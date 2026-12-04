#!/bin/bash
# Build Debian package for skol-django using fpm
#
# Prerequisites:
#   sudo apt install ruby ruby-dev build-essential python3-venv python3-pip python3-build nodejs npm
#   sudo gem install fpm
#
# Usage:
#   ./build-deb.sh
#
# pypaperretriever (the skol fork's wheel) is not shipped here: it has its
# own package, python3-pypaperretriever-skol (../pypaperretriever/build_deb.sh),
# which owns /opt/skol/wheels/pypaperretriever-*.whl.  This package depends
# on it; postinst installs every wheel in /opt/skol/wheels.

set -e

cd "$(dirname "$0")"

VERSION="0.9.0"
PACKAGE="skol-django"
WHEEL_DIR="/opt/skol/wheels"
SERVICE_DIR="/usr/share/skol-django"

# Build number management - increments with each build
BUILD_NUMBER_FILE=".build-number"
if [ -f "$BUILD_NUMBER_FILE" ]; then
    BUILD_NUMBER=$(cat "$BUILD_NUMBER_FILE")
else
    BUILD_NUMBER=0
fi
BUILD_NUMBER=$((BUILD_NUMBER + 1))
echo "$BUILD_NUMBER" > "$BUILD_NUMBER_FILE"

FULL_VERSION="${VERSION}-${BUILD_NUMBER}"

# Version-specific installation directory
VERSION_DIR="/opt/skol/django-versions/${FULL_VERSION}"

echo "=== Building Debian package with fpm (${PACKAGE} ${FULL_VERSION}) ==="

# Clean previous builds
rm -rf dist/ build/ *.egg-info deb_dist/ staging/

# Create output and staging directories
mkdir -p deb_dist
mkdir -p staging${WHEEL_DIR}
mkdir -p staging${SERVICE_DIR}
mkdir -p staging${VERSION_DIR}

# Build the React frontend (webpack bundles under static/js)
echo "Building React frontend..."
cd "$(dirname "$0")"
if [ -d "frontend" ]; then
    cd frontend
    if [ ! -d "node_modules" ]; then
        echo "Installing npm dependencies (omitting optional deps for smaller install)..."
        npm install --omit=optional
    fi
    echo "Running webpack build..."
    npm run build
    cd ..
else
    echo "Warning: frontend directory not found, skipping React build"
fi

# Check that all migrations are up to date
# This catches missing migrations at build time rather than at install time
echo "Checking Django migrations are up to date..."
if python3 manage.py makemigrations --check --dry-run 2>/dev/null; then
    echo "All migrations are up to date."
else
    echo "ERROR: There are model changes without migrations!"
    echo "Run 'python manage.py makemigrations' and commit the migration files."
    exit 1
fi

# Build the wheel
echo "Building Python wheel..."
python3 -m build --wheel --outdir dist/

# Copy wheels to staging area
cp dist/*.whl staging${WHEEL_DIR}/

# Copy service file to staging area
cp debian/skol-django.service staging${SERVICE_DIR}/

# Copy Django application files
echo "Copying Django application files..."
cp manage.py staging${VERSION_DIR}/
cp -r skolweb staging${VERSION_DIR}/
cp -r search staging${VERSION_DIR}/
cp -r accounts staging${VERSION_DIR}/
cp -r contact staging${VERSION_DIR}/
cp -r templates staging${VERSION_DIR}/
cp -r static staging${VERSION_DIR}/

# Remove __pycache__ directories and .pyc files
find staging${VERSION_DIR} -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find staging${VERSION_DIR} -type f -name "*.pyc" -delete 2>/dev/null || true

# Inject version into postinst and prerm templates
echo "Injecting version ${FULL_VERSION} into debian scripts..."
mkdir -p staging_scripts
sed "s/__VERSION__/${FULL_VERSION}/g" debian/postinst.template > staging_scripts/postinst
sed "s/__VERSION__/${FULL_VERSION}/g" debian/prerm.template > staging_scripts/prerm
chmod 755 staging_scripts/postinst staging_scripts/prerm

# Build the deb using fpm from the staging directory
# --no-auto-depends prevents fpm from generating dependencies automatically
fpm -s dir -t deb \
    --name "$PACKAGE" \
    --version "$FULL_VERSION" \
    --license "GPL-3.0-or-later" \
    --description "Django web application for SKOL taxonomic search and user management" \
    --maintainer "La Monte Henry Piggy Yarroll <piggy@piggy.com>" \
    --url "https://github.com/piggyatbaqaqi/skol" \
    --category "python" \
    --architecture all \
    --no-auto-depends \
    --depends python3.14 \
    --depends python3.14-venv \
    --depends skol \
    --depends "python3-pypaperretriever-skol (>= 1.0.1.post7)" \
    --deb-user root \
    --deb-group root \
    --after-install staging_scripts/postinst \
    --before-remove staging_scripts/prerm \
    --package "deb_dist/${PACKAGE}_${FULL_VERSION}_all.deb" \
    -C staging \
    .

# Clean up staging
rm -rf staging/ staging_scripts/

echo "=== Done ==="
echo "Debian package created:"
ls -la deb_dist/*.deb
