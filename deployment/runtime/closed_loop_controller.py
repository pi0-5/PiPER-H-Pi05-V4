import argparse
import time
from pathlib import Path

import numpy as np

from mock_robot import MockRobot
from experiment_logger import ExperimentLogger
from action_safety import audit_actions
from trajectory_retime import retime_trajectory


ROOT = Path(__file__).resolve().parent.parent


class MockPolicy:

    def __init__(self, scenario="normal"):

        self.scenario = scenario

    def infer(self, state):

        if self.scenario == "model_error":
            raise ConnectionError("Mock model disconnected")

        actions = np.repeat(
            state[None, :],
            20,
            axis=0
        )

        if self.scenario == "normal":

            actions[:, 4] += np.linspace(
                0.001, 0.020, 20
            )

        elif self.scenario == "unsafe":

            actions[:, 1] -= 0.05

        elif self.scenario == "fast":

            actions[:, 4] += np.linspace(
                0.04, 0.20, 20
            )

        return actions


class ReplayPolicy:

    def __init__(self, path):

        with np.load(
            path, allow_pickle=False
        ) as data:

            self.state = data["state"].copy()
            self.actions = data["actions"].copy()

    def infer(self, state):

        return self.actions.copy()


class ClosedLoopController:

    def __init__(
        self,
        robot,
        policy,
        logger,
        execute_steps=1
    ):

        # 本版本仅允许Mock机械臂
        if type(robot) is not MockRobot:
            raise TypeError("Only MockRobot is allowed")

        if not 1 <= execute_steps <= 20:
            raise ValueError("Invalid execute_steps")

        self.robot = robot
        self.policy = policy
        self.logger = logger

        self.execute_steps = execute_steps

        self.status = "IDLE"
        self.completed_cycles = 0
        self.executed_actions = 0
        self.error = None

    def transition(self, status):

        self.status = status

        self.logger.log(
            "STATE_TRANSITION",
            status=status
        )

        print(f"[STATE] {status}")

    def run(self, cycles=5):

        start = time.monotonic()

        try:

            for cycle in range(cycles):

                print(
                    f"\n========== CYCLE "
                    f"{cycle+1}/{cycles} =========="
                )

                self.transition("OBSERVE")

                state, stamp = self.robot.read_state()

                if time.monotonic() - stamp > 0.5:
                    raise TimeoutError("Stale feedback")

                self.logger.log(
                    "OBSERVATION",
                    cycle=cycle,
                    state=state.tolist()
                )

                self.transition("INFERENCE")

                actions = self.policy.infer(state)

                self.transition("SAFETY_CHECK")

                report = audit_actions(
                    state, actions
                )

                self.logger.log(
                    "ACTION_AUDIT",
                    report=report
                )

                # 位置超限不能通过减速解决
                if report["current_state_violations"]:

                    raise RuntimeError(
                        "CURRENT_STATE_OUT_OF_LIMITS"
                    )

                if report["position_violations"]:

                    raise RuntimeError(
                        "JOINT_POSITION_LIMIT"
                    )

                if report["negative_gripper_count"]:

                    raise RuntimeError(
                        "NEGATIVE_GRIPPER_WIDTH"
                    )

                self.transition("RETIME")

                timestamps, retime_report = (
                    retime_trajectory(
                        state, actions
                    )
                )

                self.logger.log(
                    "RETIME_REPORT",
                    report=retime_report
                )

                if not retime_report[
                    "after"
                ]["numeric_checks_passed"]:

                    raise RuntimeError(
                        "NUMERIC_CHECK_FAILED"
                    )

                self.transition("EXECUTE_MOCK")

                for i in range(self.execute_steps):

                    duration = float(
                        timestamps[i+1] - timestamps[i]
                    )

                    feedback = self.robot.execute(
                        actions[i],
                        duration
                    )

                    self.executed_actions += 1

                    self.logger.log(
                        "MOCK_EXECUTION",
                        action=actions[i].tolist(),
                        feedback=feedback.tolist(),
                        duration_s=duration
                    )

                self.completed_cycles += 1

                print(
                    "Executed mock actions:",
                    self.executed_actions
                )

            self.transition("FINISHED")

        except Exception as e:

            self.error = str(e)

            self.robot.stop()

            self.transition("ABORT")

            self.logger.log(
                "ERROR",
                reason=self.error
            )

            print("Task aborted:", self.error)

        finally:

            self.robot.stop()

            summary = {
                "status": self.status,
                "completed_cycles": self.completed_cycles,
                "executed_actions": self.executed_actions,
                "error": self.error,
                "elapsed_s": (
                    time.monotonic() - start
                ),
                "execution_backend": "MOCK",
                "real_motion_authorized": False
            }

            path = self.logger.save_summary(
                summary
            )

            print("\n========== SUMMARY ==========")

            for key, value in summary.items():
                print(f"{key}: {value}")

            print("Saved:", path)

        return summary


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scenario",
        choices=[
            "normal",
            "unsafe",
            "fast",
            "feedback_error",
            "model_error"
        ],
        default="normal"
    )

    parser.add_argument(
        "--cycles",
        type=int,
        default=5
    )

    parser.add_argument(
        "--prediction",
        type=Path,
        default=None
    )

    args = parser.parse_args()

    if args.cycles <= 0:
        raise ValueError("Invalid cycles")

    if args.prediction:

        policy = ReplayPolicy(
            args.prediction
        )

        robot = MockRobot(
            policy.state
        )

        # 固定预测记录仅做单轮测试
        cycles = 1

    else:

        robot = MockRobot()

        policy = MockPolicy(
            args.scenario
        )

        cycles = args.cycles

    if args.scenario == "feedback_error":
        robot.feedback_fault = True

    logger = ExperimentLogger(
        ROOT / "results/closed_loop"
    )

    controller = ClosedLoopController(
        robot,
        policy,
        logger,
        execute_steps=1
    )

    controller.run(cycles=cycles)


if __name__ == "__main__":
    main()
