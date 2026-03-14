from controller import Robot, Keyboard, Motion
import numpy as np
import math
import csv
import behaviour_multi as behaviour_multi
import json
import path_planner
import planner_fsm_bridge
import Pose2D

# Copyright 1996-2024 Cyberbotics Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#modified by Longyi Chen

class Nao (Robot):
    PHALANX_MAX = 8

    # load motion files
    def loadMotionFiles(self):
        self.handWave = Motion('../../motions/HandWave.motion')
        self.forwards = Motion('../../motions/Forwards50.motion')
        self.backwards = Motion('../../motions/Backwards.motion')
        self.sideStepLeft = Motion('../../motions/SideStepLeft.motion')
        self.sideStepRight = Motion('../../motions/SideStepRight.motion')
        self.turnLeft60 = Motion('../../motions/TurnLeft60.motion')
        self.turnRight60 = Motion('../../motions/TurnRight60.motion')
        self.wipeForhead = Motion('../../motions/WipeForehead.motion')
        self.standUpFromFront = Motion('../../motions/StandUpFromFront.motion')

    def startMotion(self, motion):
        # interrupt current motion
        if self.currentlyPlaying:
            self.currentlyPlaying.stop()

        # start new motion
        motion.play()
        self.currentlyPlaying = motion

    # the accelerometer axes are oriented as on the real robot
    # however the sign of the returned values may be opposite
    def printAcceleration(self):
        acc = self.accelerometer.getValues()
        print('----------accelerometer----------')
        print('acceleration: [ x y z ] = [%f %f %f]' % (acc[0], acc[1], acc[2]))

    # the gyro axes are oriented as on the real robot
    # however the sign of the returned values may be opposite
    def printGyro(self):
        vel = self.gyro.getValues()
        print('----------gyro----------')
        # z value is meaningless due to the orientation of the Gyro
        print('angular velocity: [ x y ] = [%f %f]' % (vel[0], vel[1]))

    def printGps(self):
        p = self.gps.getValues()
        print('----------gps----------')
        print('position: [ x y z ] = [%f %f %f]' % (p[0], p[1], p[2]))

    # the InertialUnit roll/pitch angles are equal to naoqi's AngleX/AngleY
    def printInertialUnit(self):
        rpy = self.inertialUnit.getRollPitchYaw()
        print('----------inertial unit----------')
        print('roll/pitch/yaw: [%f %f %f]' % (rpy[0], rpy[1], rpy[2]))

    def printFootSensors(self):
        fsv = []  # force sensor values

        fsv.append(self.fsr[0].getValues())
        fsv.append(self.fsr[1].getValues())

        left = []
        right = []

        newtonsLeft = 0
        newtonsRight = 0

        # The coefficients were calibrated against the real
        # robot so as to obtain realistic sensor values.
        left.append(fsv[0][2] / 3.4 + 1.5 * fsv[0][0] + 1.15 * fsv[0][1])  # Left Foot Front Left
        left.append(fsv[0][2] / 3.4 + 1.5 * fsv[0][0] - 1.15 * fsv[0][1])  # Left Foot Front Right
        left.append(fsv[0][2] / 3.4 - 1.5 * fsv[0][0] - 1.15 * fsv[0][1])  # Left Foot Rear Right
        left.append(fsv[0][2] / 3.4 - 1.5 * fsv[0][0] + 1.15 * fsv[0][1])  # Left Foot Rear Left

        right.append(fsv[1][2] / 3.4 + 1.5 * fsv[1][0] + 1.15 * fsv[1][1])  # Right Foot Front Left
        right.append(fsv[1][2] / 3.4 + 1.5 * fsv[1][0] - 1.15 * fsv[1][1])  # Right Foot Front Right
        right.append(fsv[1][2] / 3.4 - 1.5 * fsv[1][0] - 1.15 * fsv[1][1])  # Right Foot Rear Right
        right.append(fsv[1][2] / 3.4 - 1.5 * fsv[1][0] + 1.15 * fsv[1][1])  # Right Foot Rear Left

        for i in range(0, len(left)):
            left[i] = max(min(left[i], 25), 0)
            right[i] = max(min(right[i], 25), 0)
            newtonsLeft += left[i]
            newtonsRight += right[i]

        print('----------foot sensors----------')
        print('+ left ---- right +')
        print('+-------+ +-------+')
        print('|' + str(round(left[0], 1)) +
              '  ' + str(round(left[1], 1)) +
              '| |' + str(round(right[0], 1)) +
              '  ' + str(round(right[1], 1)) +
              '|  front')
        print('| ----- | | ----- |')
        print('|' + str(round(left[3], 1)) +
              '  ' + str(round(left[2], 1)) +
              '| |' + str(round(right[3], 1)) +
              '  ' + str(round(right[2], 1)) +
              '|  back')
        print('+-------+ +-------+')
        print('total: %f Newtons, %f kilograms'
              % ((newtonsLeft + newtonsRight), ((newtonsLeft + newtonsRight) / 9.81)))

    def printFootBumpers(self):
        ll = self.lfootlbumper.getValue()
        lr = self.lfootrbumper.getValue()
        rl = self.rfootlbumper.getValue()
        rr = self.rfootrbumper.getValue()
        print('----------foot bumpers----------')
        print('+ left ------ right +')
        print('+--------+ +--------+')
        print('|' + str(ll) + '  ' + str(lr) + '| |' + str(rl) + '  ' + str(rr) + '|')
        print('|        | |        |')
        print('|        | |        |')
        print('+--------+ +--------+')

    def printUltrasoundSensors(self):
        dist = []
        for i in range(0, len(self.us)):
            dist.append(self.us[i].getValue())

        print('-----ultrasound sensors-----')
        print('left: %f m, right %f m' % (dist[0], dist[1]))

    def printCameraImage(self, camera):
        scaled = 2  # defines by which factor the image is subsampled
        width = camera.getWidth()
        height = camera.getHeight()

        # read rgb pixel values from the camera
        image = camera.getImage()

        print('----------camera image (gray levels)---------')
        print('original resolution: %d x %d, scaled to %d x %f'
              % (width, height, width / scaled, height / scaled))

        for y in range(0, height // scaled):
            line = ''
            for x in range(0, width // scaled):
                gray = camera.imageGetGray(image, width, x * scaled, y * scaled) * 9 / 255  # rescale between 0 and 9
                line = line + str(int(gray))
            print(line)

    def setAllLedsColor(self, rgb):
        # these leds take RGB values
        for i in range(0, len(self.leds)):
            self.leds[i].set(rgb)

        # ear leds are single color (blue)
        # and take values between 0 - 255
        self.leds[5].set(rgb & 0xFF)
        self.leds[6].set(rgb & 0xFF)

    def setHandsAngle(self, angle):
        for i in range(0, self.PHALANX_MAX):
            clampedAngle = angle
            if clampedAngle > self.maxPhalanxMotorPosition[i]:
                clampedAngle = self.maxPhalanxMotorPosition[i]
            elif clampedAngle < self.minPhalanxMotorPosition[i]:
                clampedAngle = self.minPhalanxMotorPosition[i]

            if len(self.rphalanx) > i and self.rphalanx[i] is not None:
                self.rphalanx[i].setPosition(clampedAngle)
            if len(self.lphalanx) > i and self.lphalanx[i] is not None:
                self.lphalanx[i].setPosition(clampedAngle)

    def printHelp(self):
        print('----------nao_demo_python----------')
        print('Use the keyboard to control the robots (one at a time)')
        print('(The 3D window need to be focused)')
        print('[Up][Down]: move one step forward/backwards')
        print('[<-][->]: side step left/right')
        print('[Shift] + [<-][->]: turn left/right')
        print('[U]: print ultrasound sensors')
        print('[A]: print accelerometers')
        print('[G]: print gyros')
        print('[S]: print gps')
        print('[I]: print inertial unit (roll/pitch/yaw)')
        print('[F]: print foot sensors')
        print('[B]: print foot bumpers')
        print('[Home][End]: print scaled top/bottom camera image')
        print('[PageUp][PageDown]: open/close hands')
        print('[7][8][9]: change all leds RGB color')
        print('[0]: turn all leds off')
        print('[T]: perform Tai chi movements')
        print('[W]: wipe its forehead')
        print('[H]: print this help message')

    def findAndEnableDevices(self):
        # get the time step of the current world.
        self.timeStep = int(self.getBasicTimeStep())

        # camera
        self.cameraTop = self.getDevice("CameraTop")
        self.cameraBottom = self.getDevice("CameraBottom")
        self.cameraTop.enable(4 * self.timeStep)
        self.cameraBottom.enable(4 * self.timeStep)

        # accelerometer
        self.accelerometer = self.getDevice('accelerometer')
        self.accelerometer.enable(4 * self.timeStep)

        # gyro
        self.gyro = self.getDevice('gyro')
        self.gyro.enable(4 * self.timeStep)

        # gps
        self.gps = self.getDevice('gps')
        self.gps.enable(4 * self.timeStep)

        # inertial unit
        self.inertialUnit = self.getDevice('inertial unit')
        self.inertialUnit.enable(self.timeStep)

        # ultrasound sensors
        self.us = []
        usNames = ['Sonar/Left', 'Sonar/Right']
        for i in range(0, len(usNames)):
            self.us.append(self.getDevice(usNames[i]))
            self.us[i].enable(self.timeStep)

        # foot sensors
        self.fsr = []
        fsrNames = ['LFsr', 'RFsr']
        for i in range(0, len(fsrNames)):
            self.fsr.append(self.getDevice(fsrNames[i]))
            self.fsr[i].enable(self.timeStep)

        # foot bumpers
        self.lfootlbumper = self.getDevice('LFoot/Bumper/Left')
        self.lfootrbumper = self.getDevice('LFoot/Bumper/Right')
        self.rfootlbumper = self.getDevice('RFoot/Bumper/Left')
        self.rfootrbumper = self.getDevice('RFoot/Bumper/Right')
        self.lfootlbumper.enable(self.timeStep)
        self.lfootrbumper.enable(self.timeStep)
        self.rfootlbumper.enable(self.timeStep)
        self.rfootrbumper.enable(self.timeStep)

        # there are 7 controlable LED groups in Webots
        self.leds = []
        self.leds.append(self.getDevice('ChestBoard/Led'))
        self.leds.append(self.getDevice('RFoot/Led'))
        self.leds.append(self.getDevice('LFoot/Led'))
        self.leds.append(self.getDevice('Face/Led/Right'))
        self.leds.append(self.getDevice('Face/Led/Left'))
        self.leds.append(self.getDevice('Ears/Led/Right'))
        self.leds.append(self.getDevice('Ears/Led/Left'))

        # get phalanx motor tags
        # the real Nao has only 2 motors for RHand/LHand
        # but in Webots we must implement RHand/LHand with 2x8 motors
        self.lphalanx = []
        self.rphalanx = []
        self.maxPhalanxMotorPosition = []
        self.minPhalanxMotorPosition = []
        for i in range(0, self.PHALANX_MAX):
            self.lphalanx.append(self.getDevice("LPhalanx%d" % (i + 1)))
            self.rphalanx.append(self.getDevice("RPhalanx%d" % (i + 1)))

            # assume right and left hands have the same motor position bounds
            self.maxPhalanxMotorPosition.append(self.rphalanx[i].getMaxPosition())
            self.minPhalanxMotorPosition.append(self.rphalanx[i].getMinPosition())

        # shoulder pitch motors
        self.RShoulderPitch = self.getDevice("RShoulderPitch")
        self.LShoulderPitch = self.getDevice("LShoulderPitch")

        # keyboard
        self.keyboard = self.getKeyboard()
        self.keyboard.enable(10 * self.timeStep)

    def __init__(self):
        Robot.__init__(self)
        self.currentlyPlaying = False
        TIME_STEP_MS = int(self.getBasicTimeStep())
        self.world = None
        self.id = self.getName()

        # Initialize stuff
        self.findAndEnableDevices()
        self.loadMotionFiles()
        self.printHelp()

        # Role will be created once we receive the first world state
        self.role = None
        self.team_side = None
        self.home_pos = None

        self.elaspedTimeForNavigation = 0.0
        self.elaspedTimeForDecision = 0.0


    def run(self):
        # arms slightly forward
        self.getDevice('LShoulderPitch').setPosition(math.pi * 0.5)
        self.getDevice('RShoulderPitch').setPosition(math.pi * 0.5)

        TIME_STEP_MS = int(self.getBasicTimeStep())
        current_state = "STANDBY"
        dur = 0.0

        def setState(state, duration=-1.0):
            nonlocal current_state, dur
            current_state = state
            dur = float(duration)

        def angle_between(p1, p2):
            x1, z1 = p1
            x2, z2 = p2
            return math.atan2(z2 - z1, x2 - x1)

        while self.step(TIME_STEP_MS) != -1:
            # Read world state from customData (set by Supervisor)
            cd = self.getCustomData()
            if cd:
                try:
                    self.world = json.loads(cd)
                except Exception:
                    self.world = None
            self.elaspedTimeForDecision+=TIME_STEP_MS/1000.0
            self.elaspedTimeForNavigation+=TIME_STEP_MS/1000.0


            if not self.world:
                # If no world data, stay idle
                setState("STANDBY")
            else:
                my_pos = self.world["robots"][self.id]["pos"]
                my_facing = self.world["robots"][self.id]["facing"]
                ball_pos = self.world["ball"]
                # Create role on first valid world message
                if self.role is None:
                    self.home_pos = (my_pos[0], my_pos[1])
                    # infer side from initial x
                    self.team_side = "left" if my_pos[0] < 0 else "right"

                    # Choose role by name
                    # Left team: NAO(3)=striker, NAO(1)=defender, NAO(0)=goalkeeper
                    # Right team: NAO(5)=striker, NAO(6)=defender, NAO(4)=goalkeeper (based on your world layout)
                    name = self.id
                    role_name = "striker"
                    if "(0)" in name or "(4)" in name:
                        role_name = "goalkeeper"
                    elif "(1)" in name or "(6)" in name:
                        role_name = "defender"
                    else:
                        role_name = "striker"

                    if role_name == "goalkeeper":
                        self.role = behaviour_multi.Goalkeeper(self.id, home_pos=self.home_pos, side=self.team_side)
                    elif role_name == "defender":
                        self.role = behaviour_multi.Defender(self.id, home_pos=self.home_pos, side=self.team_side)
                    else:
                        self.role = behaviour_multi.Striker(self.id, home_pos=self.home_pos, side=self.team_side)

                # update role home position
                self.role.setHomePos((my_pos[0], my_pos[1]))

                # step FSM
                if(self.elaspedTimeForDecision>=0.5):
                    self.elaspedTimeForDecision=0.0
                    self.role.step(self.world)
                    cmd = self.role.cmd

                if cmd in ("rotate_to_ball", "align_goal", "rotate"):
                #try to find a location which allows robot to bring balls to opposite goal
                #so it should be somewhere infront of the ball and in line of the ball and the goal
                #attempt using path_planning:
                   List[Points] = path_planner.build_waypoints(Pose2D(my_pos[0], my_pos[1], my_facing), ball_pos, obstacles= [r["pos"] for rid, r in self.world["robots"].items() if rid != self.id], avoid_radius=0.25, sidestep=0.25)    

                elif cmd in ("move_toward", "go_home"):
                    if angle_diff > 0.15:
                        setState("TURN_LEFT", 0.10)
                    elif angle_diff < -0.15:
                        setState("TURN_RIGHT", 0.10)
                    else:
                        setState("FORWARD", 0.18)

                elif cmd in ("kick_execute", "kick_prepare"):
                    setState("FORWARD", 0.25)

                else:
                    setState("STANDBY", 0.10)


                angle_diff = 0.0
                if exp_pos is not None:
                    angle_to_target = angle_between(my_pos, exp_pos)
                    angle_diff = angle_to_target - my_facing
                    angle_diff = (angle_diff + math.pi) % (2 * math.pi) - math.pi

                # Map high-level cmd to motions
                if cmd in ("rotate_to_ball", "align_goal", "rotate"):
                    if angle_diff > 0.10:
                        setState("TURN_LEFT", 0.12)
                    elif angle_diff < -0.10:
                        setState("TURN_RIGHT", 0.12)
                    else:
                        setState("STANDBY", 0.05)

                elif cmd in ("move_toward", "go_home"):
                    if angle_diff > 0.15:
                        setState("TURN_LEFT", 0.10)
                    elif angle_diff < -0.15:
                        setState("TURN_RIGHT", 0.10)
                    else:
                        setState("FORWARD", 0.18)

                elif cmd in ("kick_execute", "kick_prepare"):
                    setState("FORWARD", 0.25)

                else:
                    setState("STANDBY", 0.10)

            # duration timer
            if dur > 0:
                dur -= TIME_STEP_MS / 1000.0
                if dur <= 0:
                    current_state = "STANDBY"
                    dur = 0.0

            # apply motion
            if current_state == "FORWARD":
                self.startMotion(self.forwards)
            elif current_state == "BACKWARD":
                self.startMotion(self.backwards)
            elif current_state == "LEFT":
                self.startMotion(self.sideStepLeft)
            elif current_state == "RIGHT":
                self.startMotion(self.sideStepRight)
            elif current_state == "TURN_LEFT":
                self.startMotion(self.turnLeft60)
            elif current_state == "TURN_RIGHT":
                self.startMotion(self.turnRight60)
            elif current_state == "STAND_UP_FROM_FRONT":
                self.startMotion(self.standUpFromFront)
            else:  # STANDBY
                self.forwards.stop()
                self.backwards.stop()
                self.sideStepLeft.stop()
                self.sideStepRight.stop()
                self.turnLeft60.stop()
                self.turnRight60.stop()
                self.standUpFromFront.stop()






if __name__ == '__main__':
    robot = Nao()
    robot.run()
