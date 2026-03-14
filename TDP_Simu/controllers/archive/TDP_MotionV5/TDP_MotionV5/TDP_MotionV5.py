import sys
from FieldPlayer import FieldPlayer
from GoalKeeper import GoalKeeper
#credit to https://github.com/mtzor/NaoRoboticFootball

def main():
    # Get team and player IDs from controller arguments
    # In Webots, these are passed via controllerArgs in the robot definition
    if len(sys.argv) >= 3:
        player_id = int(sys.argv[1])
        team_id = int(sys.argv[2])
    else:
        # Default values for testing
        print("Warning: No controller arguments provided, using defaults")
        player_id = 0
        team_id = 0
    
    print(f"Starting Soccer Player - ID: {player_id}, Team: {team_id}")
    
    # Choose role based on player ID
    # Player 0 is goalkeeper, others are field players
    if player_id == 0:
        print("Role: GoalKeeper")
        player = GoalKeeper(player_id, team_id)
    else:
        print("Role: FieldPlayer")
        player = FieldPlayer(player_id, team_id)
    
    # Run the player controller
    player.run()


if __name__ == '__main__':
    main()
