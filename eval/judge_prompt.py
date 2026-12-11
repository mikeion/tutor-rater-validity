"""What the LLM judge is asked, and how its answers in the two orders are combined.

This file needs no GPU, so the tests can check the order averaging on a laptop. eval/judge.py runs the model.
"""

# One question per quality. The judge sees the conversation, the two candidate messages and one of these.
CRITERIA = {
    "Mistake_Identification": "Does the tutor recognize that the student made a mistake?",
    "Mistake_Location": "Does the tutor point to where in the student's work the mistake is?",
    "Providing_Guidance": "Does the tutor give useful guidance (a hint, explanation or question) toward fixing the mistake?",
    "Actionability": "Is it clear what the student should do next after reading the tutor's message?",
    "composite": ("Overall, which is the better tutoring move? A good response recognizes the mistake, points to "
                  "where it is, gives useful guidance, and makes the next step clear."),
}


def judge_message(conversation, first, second, criterion):
    """The judge's prompt, with `first` shown as Response A and `second` as Response B."""
    return (f"Here is a math tutoring conversation. The student has made a mistake.\n\n{conversation}\n\n"
            f"Two possible next messages from the tutor:\n\nResponse A: {first}\n\nResponse B: {second}\n\n"
            f"Question: {criterion}\nAnswer with a single letter, A or B, for the response that does this better.")


def order_average(p_a):
    """The judge's probability that the first message of each pair is better, averaged over both orders.

    p_a holds two numbers per pair: P("A") when the first message is shown as A, then P("A") when the order is
    swapped. In the swapped prompt the first message is B, so its probability of being better is 1 - P("A").
    If the judge adds the same amount to whichever message is shown first, that amount cancels: a judge that
    always says "A" with probability 0.8 gets 0.5 for every pair.
    """
    return [(p_a[2 * k] + (1 - p_a[2 * k + 1])) / 2 for k in range(len(p_a) // 2)]
