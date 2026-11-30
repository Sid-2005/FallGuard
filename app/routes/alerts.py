from flask import Blueprint, render_template, jsonify, request, current_app
from flask_login import login_required
from app.models.event import Event
from app.models.database import db
from datetime import datetime

alerts_bp = Blueprint('alerts', __name__)


def reset_active_fall_states(flask_app):
    """Reset active fall state across primary and multi-camera detectors."""
    cam = flask_app.config.get('_camera_service')
    if cam and hasattr(cam, 'reset_fall_state'):
        cam.reset_fall_state()
    det = flask_app.config.get('_detector')
    if det and hasattr(det, 'reset_fall_state'):
        det.reset_fall_state()
    mgr = flask_app.config.get('_multi_camera_manager')
    if mgr and hasattr(mgr, 'reset_all_fall_states'):
        mgr.reset_all_fall_states()


@alerts_bp.route('/')
@login_required
def index():
    falls = Event.query.filter_by(is_fall=True).order_by(Event.timestamp.desc()).limit(50).all()
    return render_template('pages/alerts.html', falls=[e.to_dict() for e in falls])

@alerts_bp.route('/resolve/<string:event_id>', methods=['POST'])
@login_required
def resolve(event_id):
    event = None
    try:
        val = int(event_id)
        event = Event.query.get(val)
    except ValueError:
        pass
    if not event:
        event = Event.query.filter_by(event_id=event_id).first_or_404()
    event.is_resolved = True
    event.resolved_at = datetime.utcnow()
    db.session.commit()
    reset_active_fall_states(current_app)
    return jsonify({'success': True})
