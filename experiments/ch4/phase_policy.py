"""Group refresh calendars, frozen before the Dev 128..159 evaluation.

Each group contains eight deep layers. All calendars observe the directory
at the same five-step stride. The labels in the paper count groups from 1,
while the code uses zero-based group indices.
"""

SCHEDULES = {
    "Even": ((0, 2), (1, 3), (0, 2), (1, 3)),
    "Focus3": ((0, 2), (2, 3), (1, 2), (2, 3)),
    "Focus4": ((0, 3), (2, 3), (1, 3), (2, 3)),
}


def due_group(name, step, group):
    """Whether this group may reselect at a positive integer decode step."""
    if group not in range(4):
        raise ValueError("Expected a group between 0 and 3")
    calendar = SCHEDULES[name]
    return step > 0 and step % 10 == 0 and group in calendar[(step // 10 - 1) % 4]
