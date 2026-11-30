"""
FallGuard AI — Role-Based Access Control (RBAC) helpers.
Enforces read-only dashboard-only access for the 'viewer' role.
"""

from flask import jsonify, redirect, render_template, request, url_for
from flask_login import current_user

VIEWER_ALLOWED_PAGE_ENDPOINTS = {
    'auth.login',
    'auth.logout',
    'auth.signup',
    'static',
    'dashboard.index',
    'dashboard.monitor',
}

VIEWER_ALLOWED_READ_API_ENDPOINTS = {
    'api.camera_status',
    'api.events',
    'api.detection_status',
    'api.live_persons',
}


def is_api_request() -> bool:
    """Return True if the request targets an API/action endpoint or expects JSON."""
    path = request.path or ''
    if path.startswith('/api/') or path.startswith('/alerts/resolve/') or path.startswith('/settings/save') or path.startswith('/settings/contacts/'):
        return True
    if path == '/analytics/data':
        return True
    if request.is_json:
        return True
    if request.method in ('POST', 'PUT', 'PATCH', 'DELETE'):
        return True
    return request.accept_mimetypes.best == 'application/json'


def enforce_viewer_restrictions():
    """Block 'viewer' users from non-dashboard pages and all write/restricted APIs."""
    if not current_user.is_authenticated:
        return None
    if getattr(current_user, 'role', None) != 'viewer':
        return None

    endpoint = request.endpoint
    if endpoint is None:
        return None

    if endpoint in VIEWER_ALLOWED_PAGE_ENDPOINTS and request.method in ('GET', 'HEAD', 'OPTIONS'):
        return None

    if endpoint in VIEWER_ALLOWED_READ_API_ENDPOINTS and request.method in ('GET', 'HEAD', 'OPTIONS'):
        return None

    # Allow auth POSTs (e.g., logout/login) if any
    if endpoint.startswith('auth.'):
        return None

    if is_api_request():
        return jsonify({
            'error': 'Forbidden: Viewer role is restricted to read-only dashboard access.'
        }), 403

    return render_template('pages/403.html'), 403


def handle_unauthorized():
    """Return 401 JSON for unauthenticated API requests; redirect browser pages to login."""
    if is_api_request():
        return jsonify({'error': 'Unauthorized: Authentication required.'}), 401
    return redirect(url_for('auth.login', next=request.url))

