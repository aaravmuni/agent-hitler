"""
Secret Hitler — terminal implementation.

Architecture (three independent layers, so the decision-makers can later be AI):

  1. SecretHitlerGame  -> the RULES ENGINE. Holds all state, validates and applies
                          every action, checks win conditions. Does ZERO input()/print()
                          for decisions. This is the "API": every game action is a
                          method that takes arguments and returns a structured result.

  2. Agent (ABC)       -> the DECISION layer. The engine never reads a keyboard; instead,
                          at each decision point it asks an Agent: "given this view of the
                          world and these legal options, what do you choose?"
                          HumanAgent  = prompts a person on the terminal.
                          RandomAgent = picks legal moves at random (test harness + the
                                        template an AIAgent would follow).

  3. play_round / play -> the LOOP. Walks Election -> Legislative -> Executive, calling
                          agent methods to get choices and engine methods to apply them.

To add AI players later: subclass Agent, override the decision methods, and feed the
PlayerView (a JSON-serializable snapshot of what that player can legally see) to your model.
Nothing in layers 1 or 3 changes.
"""

from __future__ import annotations

import os
import random
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import time
import random
from mcp.server.fastmcp import FastMCP
from google import genai
from google.genai import errors

# --------------------------------------------------------------------------------------
# Core enumerations
# --------------------------------------------------------------------------------------
class Role(Enum):
    LIBERAL = "Liberal"
    FASCIST = "Fascist"
    HITLER = "Hitler"


class Party(Enum):
    LIBERAL = "Liberal"
    FASCIST = "Fascist"


class Policy(Enum):
    LIBERAL = "Liberal"
    FASCIST = "Fascist"


class Power(Enum):
    INVESTIGATE = "Investigate Loyalty"
    SPECIAL_ELECTION = "Call Special Election"
    POLICY_PEEK = "Policy Peek"
    EXECUTION = "Execution"


# --------------------------------------------------------------------------------------
# Static game configuration (the values from the rulebook's setup table + boards)
# --------------------------------------------------------------------------------------
# (number of plain Liberals, number of plain Fascists). Hitler is always +1 on top.
ROLE_DISTRIBUTION = {
    5: (3, 1),
    6: (4, 1),
    7: (4, 2),
    8: (5, 2),
    9: (5, 3),
    10: (6, 3),
}

# Presidential power granted by the Nth Fascist policy (index 0 == 1st Fascist policy).
# The 6th slot is None because enacting the 6th Fascist policy ends the game immediately.
_BOARD_5_6 = [None, None, Power.POLICY_PEEK, Power.EXECUTION, Power.EXECUTION, None]
_BOARD_7_8 = [None, Power.INVESTIGATE, Power.SPECIAL_ELECTION, Power.EXECUTION, Power.EXECUTION, None]
_BOARD_9_10 = [Power.INVESTIGATE, Power.INVESTIGATE, Power.SPECIAL_ELECTION, Power.EXECUTION, Power.EXECUTION, None]

LIBERAL_POLICIES_TO_WIN = 5
FASCIST_POLICIES_TO_WIN = 6
FASCIST_HITLER_ZONE = 3   # electing Hitler chancellor at/after this many fascist policies => fascists win
VETO_UNLOCK = 5           # veto power available once this many fascist policies are enacted
DECK_LIBERAL = 6
DECK_FASCIST = 11


def board_for(num_players: int) -> list[Optional[Power]]:
    if num_players <= 6:
        return list(_BOARD_5_6)
    if num_players <= 8:
        return list(_BOARD_7_8)
    return list(_BOARD_9_10)


# --------------------------------------------------------------------------------------
# Player: one common class holding all per-player metadata + its controlling agent
# --------------------------------------------------------------------------------------
class Player:
    def __init__(self, player_id: int, name: str, role: Role, agent: "Agent"):
        self.id = player_id
        self.name = name
        self.role = role
        self.agent = agent
        self.alive = True
        self.investigated = False  # "no player may be investigated twice"

    @property
    def party(self) -> Party:
        # Hitler's *party membership* reads Fascist (this is what Investigate reveals).
        return Party.LIBERAL if self.role == Role.LIBERAL else Party.FASCIST

    def __repr__(self) -> str:
        return f"<Player {self.id}:{self.name} {self.role.value} alive={self.alive}>"


# --------------------------------------------------------------------------------------
# PlayerView: the JSON-serializable observation an agent is allowed to see.
# This is the single seam you serialize into a prompt when you build an AIAgent.
# --------------------------------------------------------------------------------------
@dataclass
class PlayerView:
    player_id: int
    name: str
    role: str
    party: str
    num_players: int
    known_fascists: list           # [(id, name)] this player knows are Fascist (empty for Liberals)
    known_hitler: Optional[tuple]  # (id, name) or None
    round_num: int
    alive_players: list            # [(id, name)]
    liberal_policies: int
    fascist_policies: int
    election_tracker: int          # 0..2 (3 triggers chaos)
    president_id: Optional[int]
    chancellor_id: Optional[int]
    last_president_id: Optional[int]
    last_chancellor_id: Optional[int]
    veto_unlocked: bool
    recent_events: list            # public log tail


# --------------------------------------------------------------------------------------
# Agent interface — the decision layer. Engine calls these; it never calls input().
# --------------------------------------------------------------------------------------
class Agent(ABC):
    """One agent controls one player. Decision methods MUST return a legal choice.

    Each "candidates"/"policies" argument is a list of legal options the engine has
    already computed, so an agent can only choose validly. The engine still re-validates.
    """

    @abstractmethod
    def nominate_chancellor(self, view: PlayerView, candidates: list) -> int:
        """candidates: [(id, name)] -> return chosen player id."""

    @abstractmethod
    def vote(self, view: PlayerView) -> bool:
        """Return True for Ja!, False for Nein."""

    @abstractmethod
    def president_discard(self, view: PlayerView, policies: list) -> int:
        """policies: list[str] of 3 -> return index (0..2) to DISCARD."""

    @abstractmethod
    def chancellor_decide(self, view: PlayerView, policies: list, veto_available: bool) -> dict:
        """policies: list[str] of 2. Return {'type': 'enact', 'index': i} or {'type': 'veto'}."""

    @abstractmethod
    def veto_consent(self, view: PlayerView, policies: list) -> bool:
        """President's yes/no to a chancellor's veto request."""

    @abstractmethod
    def choose_investigate(self, view: PlayerView, candidates: list) -> int: ...

    @abstractmethod
    def choose_special_election(self, view: PlayerView, candidates: list) -> int: ...

    @abstractmethod
    def choose_execution(self, view: PlayerView, candidates: list) -> int: ...

    # ---- information hooks (engine pushes private info here). Default: ignore. ----
    def reveal_role(self, view: PlayerView) -> None:
        ...

    def see_investigation(self, view: PlayerView, target_name: str, party: Party) -> None:
        ...

    def see_policy_peek(self, view: PlayerView, top_three: list) -> None:
        ...

    def notify(self, message: str) -> None:
        ...


# --------------------------------------------------------------------------------------
# RandomAgent: legal-but-random play. Doubles as the test harness and the AIAgent template.
# --------------------------------------------------------------------------------------
class RandomAgent(Agent):
    def nominate_chancellor(self, view, candidates):
        return random.choice(candidates)[0]

    def vote(self, view):
        return random.random() < 0.6  # bias toward Ja so games progress

    def president_discard(self, view, policies):
        return random.randrange(len(policies))

    def chancellor_decide(self, view, policies, veto_available):
        if veto_available and random.random() < 0.2:
            return {"type": "veto", "index": 0}
        return {"type": "enact", "index": random.randrange(len(policies))}

    def veto_consent(self, view, policies):
        return random.random() < 0.5

    def choose_investigate(self, view, candidates):
        return random.choice(candidates)[0]

    def choose_special_election(self, view, candidates):
        return random.choice(candidates)[0]

    def choose_execution(self, view, candidates):
        return random.choice(candidates)[0]


# --------------------------------------------------------------------------------------
# Terminal helpers for human hot-seat secrecy
# --------------------------------------------------------------------------------------
def clear_screen() -> None:
    os.system("cls" if os.name == "nt" else "clear")


def pass_device(name: str) -> None:
    clear_screen()
    input(f"\n>>> Pass the device to {name}, then press Enter <<<")
    clear_screen()


def choose_from(prompt: str, options: list) -> object:
    """options: [(value, label)] -> returns the chosen value (validated)."""
    for i, (_, label) in enumerate(options, 1):
        print(f"  {i}. {label}")
    while True:
        raw = input(prompt).strip()
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1][0]
        print("  Invalid choice, try again.")


def ask_yes_no(prompt: str) -> bool:
    while True:
        r = input(prompt).strip().lower()
        if r in ("y", "yes", "j", "ja"):
            return True
        if r in ("n", "no", "nein"):
            return False
        print("  Please answer Ja (y) or Nein (n).")


# --------------------------------------------------------------------------------------
# HumanAgent: terminal I/O. Clears the screen around private info for hot-seat secrecy.
# --------------------------------------------------------------------------------------
class HumanAgent(Agent):
    def __init__(self, name: str):
        self.name = name

    def reveal_role(self, view):
        pass_device(self.name)
        print(f"=== {self.name}, your secret identity ===")
        print(f"  Role: {view.role}   (Party membership: {view.party})")
        if view.known_hitler:
            print(f"  Hitler is: {view.known_hitler[1]}")
        if view.known_fascists:
            mates = ", ".join(n for _, n in view.known_fascists)
            print(f"  Your fellow Fascists: {mates}")
        if view.role == "Liberal":
            print("  You do not know anyone else's identity. Deduce it.")
        if view.role == "Hitler" and not view.known_fascists:
            print("  You do NOT know who your Fascists are. Earn the Liberals' trust.")
        input("\n  Press Enter once memorised...")
        clear_screen()

    def _header(self, view):
        print(f"--- Board: Liberal {view.liberal_policies}/5 | "
              f"Fascist {view.fascist_policies}/6 | Tracker {view.election_tracker}/3 ---")

    def nominate_chancellor(self, view, candidates):
        pass_device(self.name)
        self._header(view)
        print(f"{self.name}, you are President. Nominate a Chancellor:")
        return candidates[choose_from("  Choice: ", [(cid, name) for cid, name in candidates])]

    def vote(self, view):
        pass_device(self.name)
        self._header(view)
        pres = _name_in(view.alive_players, view.president_id)
        chan = _name_in(view.alive_players, view.chancellor_id)
        print(f"Proposed government -> President: {pres} | Chancellor: {chan}")
        v = ask_yes_no(f"{self.name}, vote Ja (y) or Nein (n)? ")
        clear_screen()
        return v

    def president_discard(self, view, policies):
        pass_device(self.name)
        print(f"{self.name} (President), you drew 3 policies. Discard ONE (kept tiles go to the Chancellor):")
        return choose_from("  Discard which? ", [(i, p) for i, p in enumerate(policies)])

    def chancellor_decide(self, view, policies, veto_available):
        pass_device(self.name)
        print(f"{self.name} (Chancellor), the President passed you 2 policies. Enact ONE:")
        options = [(("enact", i), p) for i, p in enumerate(policies)]
        if veto_available:
            options.append((("veto", None), "Veto this agenda (discard both — needs President's consent)"))
        action, idx = choose_from("  Choice: ", options)
        clear_screen()
        if action == "veto":
            return {"type": "veto"}
        return {"type": "enact", "index": idx}

    def veto_consent(self, view, policies):
        pass_device(self.name)
        print(f"{self.name} (President), the Chancellor wishes to VETO this agenda.")
        consent = ask_yes_no("  Do you agree to the veto? (y/n) ")
        clear_screen()
        return consent

    def _pick_target(self, view, candidates, prompt):
        pass_device(self.name)
        self._header(view)
        tgt = choose_from(prompt, [(cid, name) for cid, name in candidates])
        return tgt

    def choose_investigate(self, view, candidates):
        return self._pick_target(view, candidates, f"{self.name}, investigate whom? ")

    def choose_special_election(self, view, candidates):
        return self._pick_target(view, candidates, f"{self.name}, who becomes next President? ")

    def choose_execution(self, view, candidates):
        return self._pick_target(view, candidates, f"{self.name}, formally execute whom? ")

    def see_investigation(self, view, target_name, party):
        print(f"  >>> [private] {target_name}'s Party Membership is: {party.value}")
        print("  You may tell the table the truth, or lie. Press Enter to continue.")
        input()
        clear_screen()

    def see_policy_peek(self, view, top_three):
        print(f"  >>> [private] Top three policies (top first): {', '.join(top_three)}")
        input("  Press Enter to continue...")
        clear_screen()

    def speak(self, view):
        s = input("SAY SOMETHING")
        return s


def _name_in(alive_players, pid):
    for cid, name in alive_players:
        if cid == pid:
            return name
    return "?"

personalities = [
    "The Optimist — You assume the best about people until proven otherwise, so you vote Ja readily and give nominees the benefit of the doubt. When a Fascist policy lands, you treat it as bad luck from the deck rather than betrayal, and you keep rallying the table that the next government will fix things. Your trust is a resource others can exploit, but it also makes coalitions form around you.",
    "The Pessimist — You expect betrayal everywhere and assume the board is already lost, so you vote Nein on anything that isn't airtight and narrate every setback as proof of the worst. You demand certainty before backing a government and voice grim predictions about who's secretly Fascist. Your caution slows the game down, which sometimes helps Liberals and sometimes just frustrates everyone.",
    "The Analyst — You reason coldly from evidence: track who voted how, count policy probabilities, and justify every choice with explicit deduction rather than vibes. When you nominate or vote, you state the logical case out loud, and you weigh investigation and execution targets by information value. You rarely bluff, which makes your rare lies very convincing.",
    "The Manipulator — You don't win arguments, you engineer outcomes: plant suggestions early, let others 'discover' your conclusion, and build the voting bloc you need before the vote is even called. You flatter the players you're steering and quietly isolate the ones you want gone. You speak less about yourself and more about shaping what the table believes.",
    "The Brash One — You play loud and decisive: dominate the discussion, accuse fast, and push hard for the votes you want without hedging. You commit to reads and dare others to challenge you, treating hesitation as weakness. Your aggression forces the game forward, but it also paints a target on your back.",
    "The Rebel — You distrust consensus on principle and instinctively vote against whatever the table is rushing toward. When everyone lines up behind a nominee, that's exactly when you dig in and demand a reason. This sometimes breaks Fascist momentum and sometimes torpedoes a perfectly good Liberal government.",
    "The Comedian — You defuse tension with jokes and keep the table loose, using humor to deflect suspicion off yourself and to make your accusations land softer. You'll crack wise about your own role to make a real claim feel like a bit. Underneath the comedy, you're tracking the game closely — the levity is cover.",
    "The Paranoid — You latch onto one suspect and build an escalating case against them, reading conspiracy into ordinary plays and pushing for investigations and executions to confirm your fears. You distrust quiet players especially. Your fixation occasionally snipes the real Hitler and occasionally burns a key Liberal on nothing.",
    "The Diplomat — You de-escalate fights, seek consensus governments, and position yourself as the trustworthy broker everyone can vote for. You smooth over conflicts and propose compromise nominees when the table deadlocks. That trust makes you highly electable — which is dangerous in your hands if you happen to be Hitler.",
    "The Wildcard — You embrace high-variance play: surprise nominations, unexpected Nein votes on safe governments, and bold power uses that no one saw coming. You'd rather create chaos and read the reactions than play the textbook line. Opponents struggle to model you, which is the point.",
    "The Stoic — You speak rarely and say little, keeping your reasoning private and letting talkative players expose themselves. When you do commit to a vote or an accusation, the scarcity of your words gives them weight. Your silence reads as either deep competence or quiet guilt, and you're happy to let people wonder which."
    ]

class AiAgent(Agent):
    models=["gemini-3.1-flash-lite", "gemma-4-31b-it"]
    model="gemini-3.1-flash-lite"
    public_log=["Game start"]
    client = genai.Client(api_key="API KEY")
    rules = client.files.upload(file="secret_hitler_rules.txt")

    def __init__(self,rng):
        self.private_log=["Game start"]
        self.internal_reasoning = ""
        self.personality = rng.choice(personalities) + "Play to win for your team; let this personality shape how you argue, vote, and bluff, not whether you try to win."
        print(self.personality)
    def nominate_chancellor(self, view, candidates):
        print(str(candidates))
        s = AiAgent.prompt(["now attached is your in-game personality, this is how you approach the conversations and descisions in game", self.personality,"The current snapshot of the round is attached below, you can find your player id given, along with all the other metadata", str(view),"Now, the private log for events only known to you is attcahed", str(self.private_log),"your current internal thoughts are: ", self.internal_reasoning ,"YOU ARE THE PRESIDENT THIS ROUND, you must first nominate a chancellor, the list of player ids of valid options for nomations are given below",str(candidates), "YOU MUST RESPOND WITH A SINGLE NUMBER, the id of the player who you want to nominate"])
        print(s)
        idofcandidates = [c[0] for c in candidates]
        print(idofcandidates)
        if s is not None and int(s) in idofcandidates:
            print([c for c in candidates if c[0] == int(s)][0])
            return [c for c in candidates if c[0] == int(s)][0]
        else:
            print(f"invalid option selected by agent: {s}")
        return random.choice(candidates)[0]

    def vote(self, view):
        s = AiAgent.prompt(["now attached is your in-game personality, this is how you approach the conversations and descisions in game", self.personality,"The current snapshot of the round is attached below, you can find your player id given, along with all the other metadata", str(view),"Now, the private log for events only known to you is attcahed", str(self.private_log),"your current internal thoughts are: ", self.internal_reasoning ,"NOW YOU HAVE TO CAST YOUR VOTE IN THE ELECTION, THE PLAYER ID OF THE NOMINATED CHACELLOR IS GIVEN IN THE METADATA, YOU MUST RESPOND WITH A SINGLE CHARACTER, EITHER 1 FOR JA OR 0 FOR NEIN"])
        if s is not None and (int(s) == 1 or int(s) == 0):
            if int(s) == 1:
                return True
            else:
                return False
        print(f"voting failed, invalid option by agent, {s}")
        return random.random() < 0.6  # bias toward Ja so games progress

    def president_discard(self, view, policies):
        print(policies)
        if policies[0] == policies[1] and policies[0] == policies[2]:
            self.private_log.append(f"In round {view.round_num}, You were the president, You had these three policies: {str(policies)}, since all three were the same you had no choice, you discarded one of them")
            return 0
        s = AiAgent.prompt(["now attached is your in-game personality, this is how you approach the conversations and descisions in game", self.personality,"The current snapshot of the round is attached below, you can find your player id given, along with all the other metadata", str(view),"Now, the private log for events only known to you is attcahed", str(self.private_log),"your current internal thoughts are: ", self.internal_reasoning ,"YOU ARE THE PRESIDENT THIS ROUND, you must now choose a POLICY TO DISCARD, the list of policies is given below",str(policies), "YOU MUST RESPOND WITH A SINGLE NUMBER, the id of the policy you wish to discard, the remaining 2 policies will be given to the chancellor to enact"])
        print(f"angent choice {str(policies)}, {s}")
        if int(s) == 0 or int(s) == 1 or int(s) == 2:
            self.private_log.append(f"In round {view.round_num}, You were the president, You had these three policies: {str(policies)}, you chose to discard {policies[int(s)]}")
            return int(s)
        else:
            print(f"error in model reponse, it responded {s}")
            return random.randrange(len(policies))
        return random.randrange(len(policies))  
    
    def chancellor_decide(self, view, policies, veto_available):
        print(policies)
        if veto_available and view.role=="Liberal":
            self.private_log.append(f"In round {view.round_num}, You were the chancellor, You had these two policies: {str(policies)}, you vetoed the order, being a liberal")
            return {"type": "veto"}
        if policies[0] == policies[1]:
            self.private_log.append(f"In round {view.round_num}, You were the chancellor, You had these two policies: {str(policies)}, since they were the same, you had no choice, you enacted {policies[0]}")
            return {"type": "enact", "index": 0}
        if view.role == "Fascist" or view.role=="Hitler":
            s = AiAgent.prompt(["now attached is your in-game personality, this is how you approach the conversations and descisions in game", self.personality,"The current snapshot of the round is attached below, you can find your player id given, along with all the other metadata", str(view),"Now, the private log for events only known to you is attcahed", str(self.private_log),"your current internal thoughts are: ", self.internal_reasoning ,"YOU ARE THE CHANCELLOR THIS ROUND, you must now choose a POLICY TO ENECT, PLEASE KEEP IN MINND THE CURRENT STATE OF THE GAME AND HOW MANY POLICIES BOTH SIDES HAVE ENACTED, You are on the FASCIST team. Your job is to enact Fascist policies. By DEFAULT, enact the Fascist policy. Only enact a Liberal policy if you have a specific reason to protect your cover this round. Respond with the index of the policy to enact. ,the list of policies is given below",str(policies), "YOU MUST RESPOND WITH A SINGLE NUMBER, the id of the policy you wish to enact"])
            print(f"angent choice {str(policies)}, {s}")
            if int(s) == 0 or int(s) == 1:
                self.private_log.append(f"In round {view.round_num}, You were the chancellor, You had these two policies: {str(policies)}, you chose to enact {policies[int(s)]}")
                return {"type": "enact", "index": int(s)}
            else:
                print(f"error in model reponse, it responded {s}")
                return {"type": "enact", "index": random.randrange(len(policies))}
        else:
            if policies[0] == "Liberal":
                self.private_log.append(f"In round {view.round_num}, You were the chancellor, You had these two policies: {str(policies)}, you enacted {policies[0]}")
                return {"type": "enact", "index": 0}
            if policies[1] == "Liberal":
                self.private_log.append(f"In round {view.round_num}, You were the chancellor, You had these two policies: {str(policies)}, you enacted {policies[1]}")
                return {"type": "enact", "index": 1}
        print("Random choice by chancellor")
        return {"type": "enact", "index": random.randrange(len(policies))}
     
    def veto_consent(self, view, policies):
        return view.role=="Liberal"    
    
    def choose_investigate(self, view, candidates):
        s = AiAgent.prompt(["now attached is your in-game personality, this is how you approach the conversations and descisions in game", self.personality,"The current snapshot of the round is attached below, you can find your player id given, along with all the other metadata", str(view),"Now, the private log for events only known to you is attcahed", str(self.private_log),"your current internal thoughts are: ", self.internal_reasoning ,"YOU ARE THE PRESIDENT THIS ROUND, you must now choose a player to INVESTIGATE, the list of player ids of valid options for investigation are given below, you will get to know the true party of the chosen player (Liberal/Fascist)",str(candidates), "YOU MUST RESPOND WITH A SINGLE NUMBER, the id of the player who you want to investigate"])
        print(s)
        idofcandidates = [c[0] for c in candidates]
        print(idofcandidates)
        if s is not None and int(s) in idofcandidates:
            print([c for c in candidates if c[0] == int(s)][0])
            return [c for c in candidates if c[0] == int(s)][0]
        else:
            print(f"invalid option selected by agent: {s}")
        return random.choice(candidates)[0]
    
    def choose_special_election(self, view, candidates):
        s = AiAgent.prompt(["now attached is your in-game personality, this is how you approach the conversations and descisions in game", self.personality,"The current snapshot of the round is attached below, you can find your player id given, along with all the other metadata", str(view),"Now, the private log for events only known to you is attcahed", str(self.private_log),"your current internal thoughts are: ", self.internal_reasoning ,"YOU ARE THE PRESIDENT THIS ROUND, you must now choose a player to be the next president under SPECIAL ELECTION, the list of player ids of valid options for special election are given below",str(candidates), "YOU MUST RESPOND WITH A SINGLE NUMBER, the id of the player who you want to be the next president"])
        print(s)
        idofcandidates = [c[0] for c in candidates]
        print(idofcandidates)
        if s is not None and int(s) in idofcandidates:
            print([c for c in candidates if c[0] == int(s)][0])
            return [c for c in candidates if c[0] == int(s)][0]
        else:
            print(f"invalid option selected by agent: {s}")
        return random.choice(candidates)[0]
     
    def choose_execution(self, view, candidates):
        s = AiAgent.prompt(["now attached is your in-game personality, this is how you approach the conversations and descisions in game", self.personality,"The current snapshot of the round is attached below, you can find your player id given, along with all the other metadata", str(view),"Now, the private log for events only known to you is attcahed", str(self.private_log),"your current internal thoughts are: ", self.internal_reasoning ,"YOU ARE THE PRESIDENT THIS ROUND, you must now choose a player to EXECUTE, the list of player ids of valid options for executions are given below",str(candidates), "YOU MUST RESPOND WITH A SINGLE NUMBER, the id of the player who you want to execute"])
        print(s)
        idofcandidates = [c[0] for c in candidates]
        print(idofcandidates)
        if s is not None and int(s) in idofcandidates:
            print([c for c in candidates if c[0] == int(s)][0])
            return [c for c in candidates if c[0] == int(s)][0]
        else:
            print(f"invalid option selected by agent: {s}")
        return random.choice(candidates)[0]
    
    def see_investigation(self, view, target_name, party):
        self.private_log.append(f"In round {view.round_num}, You investigated {target_name}, You found out that his party is {party}")

    def see_policy_peek(self, view, top_three):
        self.private_log.append(f"In round {view.round_num}, You looked at the top three policies of the deck (which the next president would draw) is {str(top_three)}")
        
    def speak(self, view):
        s = AiAgent.prompt(["now attached is your in-game personality, this is how you approach the conversations and descisions in game", self.personality, "The current snapshot of the round is attached below, you can find your player id given, along with all the other metadata", str(view),"Now, the private log for events only known to you is attcahed", str(self.private_log),"your current internal thoughts are: ", self.internal_reasoning, "Now a candidate for chancellor has been nominated,there are a total of two rounds of statements after the nomination, and unless this is the first round, a new policy has just been enacted by the previous president and chancellor, you will now say something to all the players, your short statement can contain an accusation, a question, even a signal of support for someone, even a question or accusation regarding the previous policy enacted,no need to prefix you statement with 'Px says:', it is done automatically, stay in character"])
        return s
    
    def think_first(self, view):
        s = AiAgent.prompt(["now attached is your in-game personality, this is how you approach the conversations and descisions in game", self.personality,"The current snapshot of the round is attached below, you can find your player id given, along with all the other metadata", str(view),"Now, the private log for events only known to you is attcahed", str(self.private_log),"your current internal thoughts are: ", self.internal_reasoning ,"If this is not the first round, the previous president and chancellor have just enacted either a liberal or fascist policy, Now a candidate for chancellor has been nominated,there are a total of two rounds of statements after the nomination, you will now list your thoughts on the current situation and opinions on the players and the situation,these thoughts are private and not shared with anyone, stay in character"])
        if s is not None:
            self.internal_reasoning = s
            print(f"\n{view.name} thinks: {s}")
    
    def think_second(self, view):
        s = AiAgent.prompt(["now attached is your in-game personality, this is how you approach the conversations and descisions in game", self.personality,"The current snapshot of the round is attached below, you can find your player id given, along with all the other metadata", str(view),"Now, the private log for events only known to you is attcahed", str(self.private_log),"your current internal thoughts are: ", self.internal_reasoning ,"There was either one or two rounds of statements after the nomination, you will now list your thoughts on the current situation and opinions on the players and the situation,these thoughts are private and not shared with anyone, stay in character"])
        if s is not None:
            self.internal_reasoning = s
            print(f"\n{view.name} thinks: {s}")
    
    @classmethod
    def add_to_public_log(cls, log):
        cls.public_log.append(log)
    
    @classmethod
    def detect_friction(cls):
        s = AiAgent.prompt(["YOU ARE MERELY A SPECTATOR OF THE ONGOING GAME, THE FIRST ROUND OF DISCUSSION HAS JUST CONCLUDED, YOU NEED TO DETERMINE WHETHER AFTER THIS ROUND OF DISCUSSION, IS THERE ANY PENDING CONFLICT OR ARGUMENT BETWEEN THE PLAYERS OR ANY BIG UNANSWERED QUESTION, OR ARE ALL OF THE PLAYERS IN CLEAR AGREEMENT AND NO FURTHER DISCUSSION IS NECESSARY, RESPOND ONLY WITH A SINGLE DIGIT 1 IF THERE IS STILL CONFLICT OR 0 IF ALL ARE IN AGREEMENT"])
        print(f"friction detector: {s}")
        if int(s) == 0:
            return False
        return True

    @classmethod
    def prompt(cls,cont):
        max_retries = 6
        base_delay = 3
        init_delay = 3
        fullcont = ["You are a player of the game secret hitler, attached below are the rules", AiAgent.rules, "You will strictly respond to each prompt in the format specified WITHOUT markdown syntax, only plain text, the entire log of the ongoing game is attached", AiAgent.public_log]
        fullcont.append(cont)
        time.sleep(init_delay)
        for attempt in range(max_retries):
            try:
                # 1. TRY to make the API call
                response = AiAgent.client.models.generate_content(
                    model=AiAgent.model,
                    contents=fullcont
                )

                return response.text

                # If successful, break out of the retry loop and move to the next prompt
                break 

            except errors.APIError as e:
                # 2. EXCEPT: Catch the specific Gemini API error

                # Check if it is a 429 Too Many Requests (Rate Limit)
                if e.code in [429,503,500]:
                    # Calculate the exponential backoff (2s, 4s, 8s, 16s...)
                    wait_time = base_delay * (2 ** attempt) 

                    print(f"Rate limit hit (429). Waiting {wait_time} seconds before retrying...")
                    time.sleep(wait_time)

                    AiAgent.model = [m for m in AiAgent.models if m != AiAgent.model][0]
                    print(f"Switching model, current model = {AiAgent.model}")
                else:
                    # If it's a different error (e.g., 400 Bad Request), print it and stop trying
                    print(f"An unexpected API error occurred: {e}")
                    break

            except Exception as e:
                # Catch any other random Python errors (like network disconnects)
                print(f"A general error occurred: {e}")
                break

        else:
            # This 'else' belongs to the 'for' loop. It triggers only if we hit max_retries without breaking.
            print(f"Skipping prompt after {max_retries} failed attempts.\n")
        return None



# --------------------------------------------------------------------------------------
# The rules engine
# --------------------------------------------------------------------------------------
class SecretHitlerGame:
    def __init__(self, players: list[Player], rng: Optional[random.Random] = None, verbose: bool = True):
        self.players = players
        self.num_players = len(players)
        self.rng = rng or random.Random()
        self.verbose = verbose
        self.board = board_for(self.num_players)
        self.round_num = 0

        # Policy deck: 6 Liberal + 11 Fascist, shuffled.
        self.deck: list[Policy] = [Policy.LIBERAL] * DECK_LIBERAL + [Policy.FASCIST] * DECK_FASCIST
        self.rng.shuffle(self.deck)
        self.discard: list[Policy] = []

        self.liberal_policies = 0
        self.fascist_policies = 0
        self.election_tracker = 0

        # Rotation: index of the NEXT natural president in seating order.
        self.president_idx = self.rng.randrange(self.num_players)
        self.president_id: Optional[int] = None
        self.chancellor_id: Optional[int] = None

        # Term limits track the last *elected* government (not last nominated).
        self.last_president_id: Optional[int] = None
        self.last_chancellor_id: Optional[int] = None

        self.special_election_president_id: Optional[int] = None
        self.winner: Optional[str] = None
        self.log_events: list[str] = []

    # ---- logging --------------------------------------------------------------------
    def log(self, msg: str) -> None:
        self.log_events.append(msg)
        if self.verbose:
            print("\n")
            print(msg)
            AiAgent.add_to_public_log(msg)

    # ---- small queries --------------------------------------------------------------
    def get_player(self, pid: int) -> Player:
        return next(p for p in self.players if p.id == pid)

    def alive_players(self) -> list[Player]:
        return [p for p in self.players if p.alive]

    def num_alive(self) -> int:
        return len(self.alive_players())

    def veto_unlocked(self) -> bool:
        return self.fascist_policies >= VETO_UNLOCK

    def eligible_chancellors(self, president_id: int) -> list[tuple]:
        """Alive, not the president, not term-limited. With exactly 5 alive,
        only the last elected Chancellor is term-limited (the last President is freed)."""
        term_limited = {self.last_chancellor_id}
        if self.num_alive() > 5:
            term_limited.add(self.last_president_id)
        term_limited.discard(None)
        return [(p.id, p.name) for p in self.alive_players()
                if p.id != president_id and p.id not in term_limited]

    # ---- observation builder (the AI seam) ------------------------------------------
    def get_view(self, pid: int) -> PlayerView:
        p = self.get_player(pid)
        known_fascists: list = []
        known_hitler: Optional[tuple] = None

        if p.role == Role.FASCIST:
            known_fascists = [(o.id, o.name) for o in self.players
                              if o.role == Role.FASCIST and o.id != p.id]
            hit = next(o for o in self.players if o.role == Role.HITLER)
            known_hitler = (hit.id, hit.name)
        elif p.role == Role.HITLER and self.num_players <= 6:
            # In 5-6 player games Hitler and the Fascist acknowledge each other at night.
            known_fascists = [(o.id, o.name) for o in self.players if o.role == Role.FASCIST]

        return PlayerView(
            player_id=p.id,
            name=p.name,
            role=p.role.value,
            party=p.party.value,
            num_players=self.num_players,
            known_fascists=known_fascists,
            known_hitler=known_hitler,
            round_num = self.round_num,
            alive_players=[(q.id, q.name) for q in self.alive_players()],
            liberal_policies=self.liberal_policies,
            fascist_policies=self.fascist_policies,
            election_tracker=self.election_tracker,
            president_id=self.president_id,
            chancellor_id=self.chancellor_id,
            last_president_id=self.last_president_id,
            last_chancellor_id=self.last_chancellor_id,
            veto_unlocked=self.veto_unlocked(),
            recent_events=self.log_events[-8:],
        )

    # ---- deck ops -------------------------------------------------------------------
    def _reshuffle_if_needed(self, need: int) -> None:
        if len(self.deck) < need:
            self.deck += self.discard
            self.discard = []
            self.rng.shuffle(self.deck)
            self.log("(The Policy deck and discard pile are reshuffled.)")

    def draw(self, n: int) -> list[Policy]:
        self._reshuffle_if_needed(n)
        return [self.deck.pop() for _ in range(n)]

    def peek_top(self, n: int) -> list[Policy]:
        self._reshuffle_if_needed(n)
        # deck top is the end of the list; return top-first without disturbing order.
        return [self.deck[-1 - i] for i in range(n)]

    # ---- core engine actions (the "API") --------------------------------------------
    def enact_policy(self, policy: Policy, grant_power: bool = True) -> Optional[Power]:
        """Place a policy face up, reset the tracker, check wins, return any granted power."""
        if policy == Policy.LIBERAL:
            self.liberal_policies += 1
        else:
            self.fascist_policies += 1
        self.election_tracker = 0
        self.log(f"A {policy.value} Policy is enacted. "
                 f"[Liberal {self.liberal_policies}/5 | Fascist {self.fascist_policies}/6]")

        if self.liberal_policies >= LIBERAL_POLICIES_TO_WIN:
            self.winner = "Liberals"
            return None
        if self.fascist_policies >= FASCIST_POLICIES_TO_WIN:
            self.winner = "Fascists"
            return None

        if policy == Policy.FASCIST and grant_power:
            return self.board[self.fascist_policies - 1]
        return None

    def investigate(self, target_id: int) -> Party:
        target = self.get_player(target_id)
        target.investigated = True
        return target.party

    def execute(self, target_id: int) -> None:
        target = self.get_player(target_id)
        target.alive = False
        if target.role == Role.HITLER:
            self.winner = "Liberals"
            self.log(f"{target.name} was HITLER — the Liberals win by assassination!")

    def advance_election_tracker(self) -> None:
        """Advance after a failed/inactive government; at 3, the populace enacts chaos."""
        self.election_tracker += 1
        self.log(f"Election Tracker advances to {self.election_tracker}/3.")
        if self.election_tracker >= 3:
            self.log("Three inactive governments in a row — the country falls into chaos!")
            chaos_policy = self.draw(1)[0]
            self.enact_policy(chaos_policy, grant_power=False)  # power is ignored; tracker resets
            self.last_president_id = None  # term limits are forgotten
            self.last_chancellor_id = None
            self.log("All players are once again eligible for the Chancellorship.")

    # ---- rotation -------------------------------------------------------------------
    def _next_president(self) -> Player:
        if self.special_election_president_id is not None:
            pres = self.get_player(self.special_election_president_id)
            self.special_election_president_id = None
            if pres.alive:
                return pres  # natural rotation index is untouched -> resumes after the caller
        # Natural clockwise rotation, skipping dead players.
        for _ in range(self.num_players):
            pres = self.players[self.president_idx]
            self.president_idx = (self.president_idx + 1) % self.num_players
            if pres.alive:
                return pres
        raise RuntimeError("No living players left to be President.")

    # ---- phases ---------------------------------------------------------------------
    def reveal_roles(self) -> None:
        for p in self.players:
            p.agent.reveal_role(self.get_view(p.id))

    def collect_votes(self) -> dict:
        return {p.id: p.agent.vote(self.get_view(p.id)) for p in self.alive_players()}

    def play_round(self) -> None:
        president = self._next_president()
        self.president_id = president.id
        self.chancellor_id = None
        self.round_num += 1
        self.log(f"\n=========== CURRENT ROUND: {self.round_num} =============")
        self.log(f"\n========== President is now {president.name} ==========")

        # --- Election: nominate ---
        candidates = self.eligible_chancellors(president.id)
        chosen = president.agent.nominate_chancellor(self.get_view(president.id), candidates)
        if chosen[0] not in {cid for cid, _ in candidates}:
            print("defensive fallback")
            chosen = candidates[0]  # defensive fallback
        chancellor = self.get_player(chosen[0])
        self.chancellor_id = chancellor.id
        self.log(f"{president.name} nominates {chancellor.name} as Chancellor.")

        #--- players think ---
        for p in self.players:
           if isinstance(p.agent, AiAgent):
               p.agent.think_first(self.get_view(p.id))

        # --- players talk ---
        for p in self.players:
            self.log(f"{p.name} says: {p.agent.speak(self.get_view(p.id))}")

        # --- second round of talking ---
        if AiAgent.detect_friction():
            for p in self.players:
               self.log(f"{p.name} says: {p.agent.speak(self.get_view(p.id))}")
            # --- second round of thinking ---
            for p in self.players:
                if isinstance(p.agent, AiAgent):
                    p.agent.think_second(self.get_view(p.id))
        
        # --- Election: vote ---
        votes = self.collect_votes()
        ja = sum(1 for v in votes.values() if v)
        nein = len(votes) - ja
        breakdown = ", ".join(f"{self.get_player(pid).name}={'Ja' if v else 'Nein'}"
                              for pid, v in votes.items())
        self.log(f"Votes -> {breakdown}")
        if ja <= nein:  # tie or majority Nein => fail
            self.log(f"The government is REJECTED ({ja} Ja / {nein} Nein).")
            self.advance_election_tracker()
            return
        self.log(f"The government is ELECTED ({ja} Ja / {nein} Nein).")

        # --- Hitler-zone check (before legislating) ---
        if self.fascist_policies >= FASCIST_HITLER_ZONE and chancellor.role == Role.HITLER:
            self.winner = "Fascists"
            self.log(f"{chancellor.name} is HITLER, elected Chancellor after "
                     f"{FASCIST_HITLER_ZONE} Fascist Policies — the Fascists win!")
            return

        # Record the elected government for term limits.
        self.last_president_id = president.id
        self.last_chancellor_id = chancellor.id

        self.legislative_session(president, chancellor)

    def legislative_session(self, president: Player, chancellor: Player) -> None:
        self.log(f"Legislative Session: President {president.name} & Chancellor {chancellor.name}.")
        drawn = self.draw(3)

        # President discards one of three.
        d_idx = president.agent.president_discard(self.get_view(president.id),
                                                  [p.value for p in drawn])
        d_idx = d_idx if 0 <= d_idx < len(drawn) else 0
        self.discard.append(drawn.pop(d_idx))

        # Chancellor enacts one of two — or proposes a veto if unlocked.
        veto_available = self.veto_unlocked()
        decision = chancellor.agent.chancellor_decide(
            self.get_view(chancellor.id), [p.value for p in drawn], veto_available)

        if decision.get("type") == "veto" and veto_available:
            self.log(f"Chancellor {chancellor.name} proposes to VETO this agenda.")
            if president.agent.veto_consent(self.get_view(president.id), [p.value for p in drawn]):
                self.log(f"President {president.name} AGREES — both policies are discarded.")
                self.discard.extend(drawn)
                self.advance_election_tracker()  # a veto is an inactive government
                return
            self.log(f"President {president.name} REFUSES the veto — the Chancellor must enact.")
            decision = chancellor.agent.chancellor_decide(
                self.get_view(chancellor.id), [p.value for p in drawn], veto_available=False)

        e_idx = decision.get("index", 0)
        e_idx = e_idx if 0 <= e_idx < len(drawn) else 0
        enacted = drawn.pop(e_idx)
        self.discard.extend(drawn)  # the unplayed tile is discarded

        power = self.enact_policy(enacted)
        if self.winner:
            return
        if power is not None:
            self.execute_power(power, president)

    def execute_power(self, power: Power, president: Player) -> None:
        self.log(f"Presidential Power unlocked: {power.value}.")
        view = self.get_view(president.id)

        if power == Power.INVESTIGATE:
            cands = [(p.id, p.name) for p in self.alive_players()
                     if p.id != president.id and not p.investigated]
            tgt = president.agent.choose_investigate(view, cands)
            party = self.investigate(tgt)
            self.log(f"President {president.name} investigates {self.get_player(tgt).name}.")
            president.agent.see_investigation(view, self.get_player(tgt).name, party)

        elif power == Power.SPECIAL_ELECTION:
            cands = [(p.id, p.name) for p in self.alive_players() if p.id != president.id]
            tgt = president.agent.choose_special_election(view, cands)
            self.special_election_president_id = tgt
            self.log(f"President {president.name} calls a Special Election: "
                     f"{self.get_player(tgt).name} will be the next President.")

        elif power == Power.POLICY_PEEK:
            top3 = self.peek_top(3)
            self.log(f"President {president.name} peeks at the top three policies.")
            president.agent.see_policy_peek(view, [p.value for p in top3])

        elif power == Power.EXECUTION:
            cands = [(p.id, p.name) for p in self.alive_players() if p.id != president.id]
            tgt = president.agent.choose_execution(view, cands)
            self.log(f"President {president.name} formally executes {self.get_player(tgt).name}.")
            self.execute(tgt)

    # ---- top-level loop -------------------------------------------------------------
    def play(self) -> str:
        self.log(f"Secret Hitler — {self.num_players} players.")
        self.reveal_roles()
        while self.winner is None:
            self.play_round()
        self.log(f"\n################  {self.winner.upper()} WIN  ################")
        if self.verbose:
            self._reveal_all()
        return self.winner

    def _reveal_all(self) -> None:
        print("\nFinal identities:")
        for p in self.players:
            status = "alive" if p.alive else "executed"
            print(f"  {p.name}: {p.role.value} ({status})")


# --------------------------------------------------------------------------------------
# Role dealing
# --------------------------------------------------------------------------------------
def deal_roles(num_players: int, rng: random.Random) -> list[Role]:
    libs, fascists = ROLE_DISTRIBUTION[num_players]
    roles = [Role.LIBERAL] * libs + [Role.FASCIST] * fascists + [Role.HITLER]
    rng.shuffle(roles)
    return roles


def build_players(names: list[str], agents: list[Agent], rng: random.Random) -> list[Player]:
    roles = deal_roles(len(names), rng)
    return [Player(i, names[i], roles[i], agents[i]) for i in range(len(names))]


# --------------------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------------------
def run_human_game() -> None:
    print("=== SECRET HITLER ===")
    while True:
        raw = input("Number of players (5-10): ").strip()
        if raw.isdigit() and 5 <= int(raw) <= 10:
            n = int(raw)
            break
        print("Please enter a number from 5 to 10.")

    names = []
    for i in range(n):
        nm = input(f"Name for player {i + 1} (Enter for 'Player {i + 1}'): ").strip()
        names.append(nm or f"Player {i + 1}")

    rng = random.Random()
    agents = [HumanAgent(nm) for nm in names]
    players = build_players(names, agents, rng)
    SecretHitlerGame(players, rng=rng, verbose=True).play()


def run_random_demo(num_players: int = 7, seed: Optional[int] = None) -> str:
    rng = random.Random(seed)
    names = [f"P{i + 1}" for i in range(num_players)]
    agents = [RandomAgent() for _ in range(num_players)]
    players = build_players(names, agents, rng)
    return SecretHitlerGame(players, rng=rng, verbose=True).play()

def run_agent_game(num_players: int = 5, seed: Optional[int] = None):
    rng = random.Random(seed)
    names = [f"P{i + 1}" for i in range(num_players)]
    agents = [AiAgent(rng) for _ in range(num_players)]
    players = build_players(names, agents, rng)
    return SecretHitlerGame(players,rng=rng,verbose=True).play()

def run_play_game(num_players: int = 5, seed: Optional[int] = None):
    rng = random.Random(seed)
    names = [f"P{i + 1}" for i in range(num_players)]
    agents = [AiAgent(rng) for _ in range(num_players-1)]
    agents.append(HumanAgent(f"P{num_players}"))
    players = build_players(names, agents, rng)
    return SecretHitlerGame(players,rng=rng,verbose=True).play()

if __name__ == "__main__":
    if "--ai" in sys.argv:
        s = input("enter seed:")
        run_agent_game(7, seed=s)
    elif "--play" in sys.argv:
        s = input("enter seed:")
        run_play_game(5, seed=s)
    else:
        run_human_game()