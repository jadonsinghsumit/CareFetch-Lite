"""The text the agent model reads: the system instruction and the first message.

The prompt is the same for every belief variant (B1, B2, B3). Only the
"Memory" block, which the belief tracker writes, changes between variants.
That keeps the E2 comparison fair: same agent, different memory.

The prompt tells the model what the robot may know: room names, object names,
where the person is, and how reliable the sensors are. It never says where
the objects are.
"""

from carefetch.schemas.world import WorldConfig

SYSTEM_INSTRUCTION_TEMPLATE = """\
You control a home robot that fetches household items for a person with limited mobility.

The home
- Rooms: {room_list}.
- Objects that exist in this home: {object_list}.
- The person is in the {human_room}.
- You do NOT know where the objects are. Use scan_room to look for them.

The robot is not perfect
- scan_room sees an object that is really there about {detection_percent}% of the time,
  and wrongly reports an object that is not there about {false_alarm_percent}% of the time.
  If a scan misses something, scanning again can help.
- pick can fail. If the object is here, try again. If pick says the object is not in this room, look elsewhere.
- Doors can be blocked, so goto can fail. Objects can be moved by other people while you work.

How to work
- Call exactly one tool per turn. You have at most {max_steps} tool calls in total.
- To deliver an object: find it, pick it, goto the {human_room}, then place it with place_name "human".
- The robot can hold only one object. Deliver it before picking the next.
- If the request is unclear (for example, it could mean more than one object), use ask_human once.
- If the request is impossible (the object does not exist in this home, or the robot cannot do it),
  call done with success false and explain why. Do not move around first.
- When every requested object has been delivered, call done with success true.
- If you get stuck after several failures, call done with success false and explain what happened.

Memory
- Each tool result includes "memory": what you currently believe about where objects are.
- Entries marked "stale" or "contradicted" may be wrong. Check them with scan_room before relying on them.
"""

FIRST_MESSAGE_TEMPLATE = """\
Request from the person: "{instruction}"

The robot is in the {robot_room}.

Memory:
{memory_text}
"""


def build_system_instruction(config: WorldConfig, max_steps: int) -> str:
    """Fill in the system instruction with what the robot is allowed to know."""
    return SYSTEM_INSTRUCTION_TEMPLATE.format(
        room_list=", ".join(room.name for room in config.rooms),
        object_list=", ".join(world_object.name for world_object in config.objects),
        human_room=config.human_room,
        detection_percent=round(config.perception.detection_probability * 100),
        false_alarm_percent=round(config.perception.false_positive_probability * 100),
        max_steps=max_steps,
    )


def build_first_message(instruction: str, robot_room: str, memory_text: str) -> str:
    return FIRST_MESSAGE_TEMPLATE.format(instruction=instruction, robot_room=robot_room, memory_text=memory_text)
