# Remove immediate left recursion automatically
# Compute FIRST and FOLLOW sets
# Output FIRST and FOLLOW in table format
# FOLLOW uses $ as end marker

from collections import defaultdict

EPSILON = 'ε'

# ------------------ INPUT ------------------

def parse_grammar():
    n = int(input("Enter number of productions: "))
    grammar = defaultdict(list)

    print("Enter productions (Example: E->E+T|T)")
    for _ in range(n):
        prod = input().replace(" ", "")
        lhs, rhs = prod.split("->")
        for alt in rhs.split("|"):
            grammar[lhs].append(alt)

    return grammar

# ------------------ LEFT RECURSION ------------------

def remove_left_recursion(grammar):
    new_grammar = defaultdict(list)
    left_recursion_found = False

    for A in grammar:
        alpha = []
        beta = []

        for prod in grammar[A]:
            if prod.startswith(A):
                left_recursion_found = True
                alpha.append(prod[len(A):])
            else:
                beta.append(prod)

        if alpha:
            A_dash = A + "'"
            while A_dash in grammar or A_dash in new_grammar:
                A_dash += "'"

            for b in beta:
                new_grammar[A].append(b + A_dash)

            for a in alpha:
                new_grammar[A_dash].append(a + A_dash)

            new_grammar[A_dash].append(EPSILON)
        else:
            new_grammar[A].extend(grammar[A])

    return new_grammar, left_recursion_found

# ------------------ FIRST ------------------

def first_of_string(string, first, grammar):
    result = set()

    if string == "":
        result.add(EPSILON)
        return result

    i = 0
    while i < len(string):
        symbol = string[i]

        if symbol not in grammar:
            result.add(symbol)
            return result
        else:
            result |= (first[symbol] - {EPSILON})
            if EPSILON in first[symbol]:
                i += 1
            else:
                return result

    result.add(EPSILON)
    return result


def compute_first(grammar):
    first = defaultdict(set)

    changed = True
    while changed:
        changed = False
        for A in grammar:
            for prod in grammar[A]:
                before = len(first[A])
                first[A] |= first_of_string(prod, first, grammar)
                if len(first[A]) > before:
                    changed = True

    return first

# ------------------ FOLLOW ------------------

def compute_follow(grammar, first, start_symbol):
    follow = defaultdict(set)
    follow[start_symbol].add('$')

    changed = True
    while changed:
        changed = False
        for A in grammar:
            for prod in grammar[A]:
                for i in range(len(prod)):
                    B = prod[i]
                    if B in grammar:
                        beta = prod[i+1:]
                        before = len(follow[B])

                        first_beta = first_of_string(beta, first, grammar)
                        follow[B] |= (first_beta - {EPSILON})

                        if EPSILON in first_beta or beta == "":
                            follow[B] |= follow[A]

                        if len(follow[B]) > before:
                            changed = True

    return follow

# ------------------ PRINT TABLE ------------------

def print_grammar(grammar):
    print("\nGrammar after removing left recursion:")
    for A in grammar:
        print(f"{A} -> {' | '.join(grammar[A])}")

def print_table(grammar, first, follow):
    print("\nFIRST and FOLLOW Table:\n")
    print("{:<15} {:<30} {:<30}".format("Non-Terminal", "FIRST", "FOLLOW"))
    print("-" * 75)
    for A in grammar:
        first_set = ", ".join(sorted(first[A]))
        follow_set = ", ".join(sorted(follow[A]))
        print("{:<15} {:<30} {:<30}".format(A, first_set, follow_set))

# ------------------ MAIN ------------------

grammar = parse_grammar()

new_grammar, found = remove_left_recursion(grammar)

if found:
    print("\nLeft recursion detected and removed.")
else:
    print("\nNo left recursion found.")

print_grammar(new_grammar)

first = compute_first(new_grammar)
follow = compute_follow(new_grammar, first, list(new_grammar.keys())[0])

print_table(new_grammar, first, follow)
