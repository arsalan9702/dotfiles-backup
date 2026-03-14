from collections import defaultdict

EPS = 'ε'

def read_grammar():
    grammar = defaultdict(list)
    n = int(input("Enter number of productions: "))
    for _ in range(n):
        prod = input("Enter production: ")
        left, right = prod.split("->")
        left = left.strip()
        for alt in right.split("|"):
            grammar[left].append(alt.strip().split())
    return grammar


def remove_left_recursion(grammar):
    new_grammar = defaultdict(list)

    for A in grammar:
        alpha = []
        beta = []

        for prod in grammar[A]:
            if prod[0] == A:
                alpha.append(prod[1:])
            else:
                beta.append(prod)

        if alpha:
            A_dash = A + "'"

            for b in beta:
                new_grammar[A].append(b + [A_dash])

            for a in alpha:
                new_grammar[A_dash].append(a + [A_dash])

            new_grammar[A_dash].append([EPS])
        else:
            new_grammar[A].extend(grammar[A])

    return new_grammar


def compute_first(grammar):
    first = defaultdict(set)

    def first_of(symbols):
        if not isinstance(symbols, list):
            if symbols not in grammar:
                return {symbols}

        result = set()

        if isinstance(symbols, list):
            for sym in symbols:
                f = first_of(sym)
                result |= (f - {EPS})
                if EPS not in f:
                    return result
            result.add(EPS)
            return result

        for prod in grammar[symbols]:
            result |= first_of(prod)

        return result

    for nt in grammar:
        first[nt] |= first_of(nt)

    return first


def compute_follow(grammar, first, start):
    follow = defaultdict(set)
    follow[start].add("$")

    changed = True

    while changed:
        changed = False

        for A in grammar:
            for prod in grammar[A]:
                for i, B in enumerate(prod):
                    if B in grammar:
                        beta = prod[i+1:]

                        if beta:
                            first_beta = set()

                            for sym in beta:
                                f = first[sym] if sym in grammar else {sym}
                                first_beta |= (f - {EPS})
                                if EPS not in f:
                                    break
                            else:
                                first_beta.add(EPS)

                            before = len(follow[B])
                            follow[B] |= (first_beta - {EPS})

                            if EPS in first_beta:
                                follow[B] |= follow[A]

                            if before != len(follow[B]):
                                changed = True
                        else:
                            before = len(follow[B])
                            follow[B] |= follow[A]

                            if before != len(follow[B]):
                                changed = True

    return follow


def first_of_string(symbols, first, grammar):
    result = set()

    for sym in symbols:
        f = first[sym] if sym in grammar else {sym}
        result |= (f - {EPS})

        if EPS not in f:
            return result

    result.add(EPS)
    return result


def build_parse_table(grammar, first, follow):
    table = defaultdict(dict)

    for A in grammar:
        for prod in grammar[A]:

            first_set = first_of_string(prod, first, grammar)

            for terminal in first_set - {EPS}:
                table[A][terminal] = prod

            if EPS in first_set:
                for terminal in follow[A]:
                    table[A][terminal] = [EPS]

    return table


def print_grammar(grammar):
    for A in grammar:
        rules = [" ".join(p) for p in grammar[A]]
        print(f"{A} -> {' | '.join(rules)}")


def parse_string(table, grammar, start):
    tokens = input("Enter string to parse: ").split()
    tokens.append("$")

    stack = ["$", start]
    i = 0

    print("\nStack\t\tInput\t\tAction")

    while True:
        stack_str = " ".join(stack)
        input_str = " ".join(tokens[i:])

        top = stack[-1]
        current = tokens[i]

        if top == current == "$":
            print(stack_str, "\t", input_str, "\tAccept")
            return

        if top == current:
            stack.pop()
            i += 1
            print(stack_str, "\t", input_str, "\tmatch", current)
            continue

        if top in grammar:
            if current in table[top]:
                stack.pop()
                prod = table[top][current]

                if prod != [EPS]:
                    for sym in reversed(prod):
                        stack.append(sym)

                print(stack_str, "\t", input_str, "\t", top, "->", " ".join(prod))
            else:
                print(stack_str, "\t", input_str, "\tReject")
                return
        else:
            print(stack_str, "\t", input_str, "\tReject")
            return


grammar = read_grammar()

print("\nOriginal Grammar:")
print_grammar(grammar)

grammar = remove_left_recursion(grammar)

print("\nGrammar after removing Left Recursion:")
print_grammar(grammar)

first = compute_first(grammar)
follow = compute_follow(grammar, first, list(grammar.keys())[0])

print("\nFIRST:")
for nt in first:
    print(nt, ":", first[nt])

print("\nFOLLOW:")
for nt in follow:
    print(nt, ":", follow[nt])

table = build_parse_table(grammar, first, follow)

print("\nParsing Table:")
for nt in table:
    for t in table[nt]:
        print(f"M[{nt},{t}] = {nt} -> {' '.join(table[nt][t])}")

parse_string(table, grammar, list(grammar.keys())[0])