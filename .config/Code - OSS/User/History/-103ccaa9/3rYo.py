# Remove immediate left recursion automatically
# Compute FIRST and FOLLOW sets
# Properly handles multi-character non-terminals like E'
# Input format MUST be space separated:
# Example:
# E -> E + T | T
# T -> T * F | F
# F -> ( E ) | i

from collections import defaultdict

EPSILON = 'ε'

# ------------------ INPUT ------------------

def parse_grammar():
    n = int(input("Enter number of productions: "))
    grammar = defaultdict(list)

    print("Enter productions (Example: E -> E + T | T)")
    for _ in range(n):
        line = input().strip()
        lhs, rhs = line.split("->")
        lhs = lhs.strip()
        alternatives = rhs.split("|")

        for alt in alternatives:
            tokens = alt.strip().split()
            grammar[lhs].append(tokens)

    return grammar


# ------------------ LEFT RECURSION ------------------

def remove_left_recursion(grammar):
    new_grammar = defaultdict(list)
    left_recursion_found = False

    for A in grammar:
        alpha = []
        beta = []

        for prod in grammar[A]:
            if len(prod) > 0 and prod[0] == A:
                left_recursion_found = True
                alpha.append(prod[1:])
            else:
                beta.append(prod)

        if alpha:
            A_dash = A + "'"
            while A_dash in grammar or A_dash in new_grammar:
                A_dash += "'"

            for b in beta:
                new_grammar[A].append(b + [A_dash])

            for a in alpha:
                new_grammar[A_dash].append(a + [A_dash])

            new_grammar[A_dash].append([EPSILON])
        else:
            new_grammar[A].extend(grammar[A])

    return new_grammar, left_recursion_found


# ------------------ FIRST ------------------

def compute_first(grammar):
    first = defaultdict(set)

    changed = True
    while changed:
        changed = False
        for A in grammar:
            for prod in grammar[A]:
                before = len(first[A])

                if prod == [EPSILON]:
                    first[A].add(EPSILON)
                else:
                    for symbol in prod:
                        if symbol not in grammar:  # terminal
                            first[A].add(symbol)
                            break
                        else:
                            first[A] |= (first[symbol] - {EPSILON})
                            if EPSILON not in first[symbol]:
                                break
                    else:
                        first[A].add(EPSILON)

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
                        before = len(follow[B])
                        beta = prod[i+1:]

                        if beta:
                            first_beta = set()
                            for symbol in beta:
                                if symbol not in grammar:
                                    first_beta.add(symbol)
                                    break
                                else:
                                    first_beta |= (first[symbol] - {EPSILON})
                                    if EPSILON not in first[symbol]:
                                        break
                            else:
                                first_beta.add(EPSILON)

                            follow[B] |= (first_beta - {EPSILON})

                            if EPSILON in first_beta:
                                follow[B] |= follow[A]
                        else:
                            follow[B] |= follow[A]

                        if len(follow[B]) > before:
                            changed = True

    return follow


# ------------------ PRINT ------------------

def print_grammar(grammar):
    print("\nGrammar after removing left recursion:")
    for A in grammar:
        productions = [" ".join(prod) for prod in grammar[A]]
        print(f"{A} -> {' | '.join(productions)}")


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