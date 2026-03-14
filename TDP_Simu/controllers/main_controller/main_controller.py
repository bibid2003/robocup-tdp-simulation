import os
import sys

_THIS_DIR = os.path.dirname(__file__)
_CONTROLLERS_DIR = os.path.abspath(os.path.join(_THIS_DIR, ".."))
if _CONTROLLERS_DIR not in sys.path:
    sys.path.insert(0, _CONTROLLERS_DIR)

from behaviour.DynamicFieldPlayer import DynamicFieldPlayer
from behaviour.GoalKeeper import GoalKeeper


def _parse_args(argv):
    if len(argv) >= 2:
        parts = argv[1].strip().split()
        if len(parts) == 2:
            try:
                return int(parts[0]), int(parts[1])
            except ValueError:
                pass

    if len(argv) >= 3:
        try:
            return int(argv[1]), int(argv[2])
        except ValueError:
            pass

    print("Warning: Invalid or missing controllerArgs. Using defaults player_id=0, team_id=0.")
    return 0, 0


def main():
    player_id, team_id = _parse_args(sys.argv)

    role="GK" if player_id==0 else "FIELD"
    print(f"Starting Soccer Player - ID: {player_id}, Team: {team_id}")
    print(f"Role: {role}")
    if role=="GK":
        player=GoalKeeper(player_id, team_id)
    else:
        player=DynamicFieldPlayer(player_id, team_id)
    player.run()


if __name__ == "__main__":
    main()
