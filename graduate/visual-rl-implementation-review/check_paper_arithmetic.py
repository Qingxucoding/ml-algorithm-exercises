"""Independent arithmetic and conditional physics checks; not a game reproduction."""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, math

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--paper-pdf', type=Path, help='Optional local copy for provenance hashing')
args = parser.parse_args()
force = 85.0
vx_scale, vy_scale, gravity = 0.15, 0.25, 0.5
start_x, target_left, target_right = 150.0, 280.0, 360.0
flight_time = 2.0 * vy_scale * force / gravity
coefficient = 2.0 * vx_scale * vy_scale / gravity
left_distance, right_distance = target_left - start_x, target_right - start_x
center_distance = (target_left + target_right) / 2.0 - start_x
result = {
    'generated_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
    'paper': 'arXiv:2509.00483v1',
    'source_pdf_sha256': hashlib.sha256(args.paper_pdf.read_bytes()).hexdigest() if args.paper_pdf else None,
    'kind': 'independent_arithmetic_and_conditional_model_check',
    'not_a_game_reproduction': True,
    'assumptions': ['same_height', 'point_character', 'no_horizontal_acceleration',
                    'continuous_ballistic_motion', 'published_coefficients_share_time_units',
                    'no_hidden_scaling_or_collision_rule'],
    'reported_rate_arithmetic': {
        'initial_rate': 0.68, 'final_rate': 0.91,
        'percentage_point_change': (0.91 - 0.68) * 100.0,
        'relative_percent_change': (0.91 - 0.68) / 0.68 * 100.0,
    },
    'conditional_physics': {
        'force': force, 'vx_scale': vx_scale, 'vy_upward_scale': vy_scale, 'gravity': gravity,
        'flight_time': flight_time, 'distance_coefficient': coefficient,
        'horizontal_distance': coefficient * force * force,
        'landing_x': start_x + coefficient * force * force,
        'platform_x_interval': [target_left, target_right],
        'required_force_interval': [math.sqrt(left_distance / coefficient),
                                    math.sqrt(right_distance / coefficient)],
        'center_force': math.sqrt(center_distance / coefficient),
        'falls_in_platform_under_assumptions': target_left <= start_x + coefficient * force * force <= target_right,
        'unit_step_euler_distance_examples': [vx_scale * force * (force - 1.0),
                                               vx_scale * force * (force + 1.0)],
    },
    'interpretation': 'Incompatibility under stated assumptions; not a claim about unobserved author code.',
}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps(result, ensure_ascii=False, indent=2))
