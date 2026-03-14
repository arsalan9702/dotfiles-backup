from collections import defaultdict

# ---------- INPUT GRAMMAR ----------
def input_grammar():
    grammar = defaultdict(list)
    n = int(input("Enter number of productions: "))
    for _ in range(n):
        prod = input("Enter production (A->aB|b): ")
        left, right = prod.split("->")
        rules = right.split("|")
        grammar[left].extend(rules)
    return grammar


# ---------- REMOVE LEFT RECURSION ----------
def remove_left_recursion(grammar):
    new_grammar = defaultdict(list)

    for non_terminal in grammar:
        alpha = []
        beta = []

        for prod in grammar[non_terminal]:
            if prod.startswith(non_terminal):
                alpha.append(prod[len(non_terminal):])
            else:
                beta.append(prod)

        if alpha:
            new_nt = non_terminal + "'"
            for b in beta:
                new_grammar[non_terminal].append(b + new_nt)
            for a in alpha:
                new_grammar[new_nt].append(a + new_nt)
            new_grammar[new_nt].append('ε')
        else:
            new_grammar[non_terminal] = grammar[non_terminal]

    return new_grammar


# ---------- LEFT FACTORING ----------
def left_factoring(grammar):
    new_grammar = defaultdict(list)

    for nt in grammar:
        prods = grammar[nt]
        prefix_map = defaultdict(list)

        for prod in prods:
            prefix_map[prod[0]].append(prod)

        if any(len(v) > 1 for v in prefix_map.values()):
            for prefix in prefix_map:
                group = prefix_map[prefix]
                if len(group) > 1:
                    new_nt = nt + "'"
                    new_grammar[nt].append(prefix + new_nt)
                    for g in group:
                        remainder = g[1:] if len(g) > 1 else 'ε'
                        new_grammar[new_nt].append(remainder)
                else:
                    new_grammar[nt].append(group[0])
        else:
            new_grammar[nt] = prods

    return new_grammar


# ---------- FIRST ----------
def compute_first(grammar):
    first = defaultdict(set)

    def first_of(symbol):
        if not symbol.isupper():
            return {symbol}

        result = set()
        for prod in grammar[symbol]:
            if prod == 'ε':
                result.add('ε')
            else:
                for ch in prod:
                    f = first_of(ch)
                    result |= (f - {'ε'})
                    if 'ε' not in f:
                        break
                else:
                    result.add('ε')
        return result

    for nt in grammar:
        first[nt] |= first_of(nt)

    return first


# ---------- FOLLOW ----------
def compute_follow(grammar, first, start):
    follow = defaultdict(set)
    follow[start].add('$')

    changed = True
    while changed:
        changed = False

        for nt in grammar:
            for prod in grammar[nt]:
                for i, symbol in enumerate(prod):
                    if symbol.isupper():
                        next_part = prod[i+1:]
                        if next_part:
                            first_next = set()
                            for ch in next_part:
                                first_next |= (first[ch] if ch.isupper() else {ch})
                                if 'ε' not in first_next:
                                    break
                            before = len(follow[symbol])
                            follow[symbol] |= (first_next - {'ε'})
                            if 'ε' in first_next:
                                follow[symbol] |= follow[nt]
                            if before != len(follow[symbol]):
                                changed = True
                        else:
                            before = len(follow[symbol])
                            follow[symbol] |= follow[nt]
                            if before != len(follow[symbol]):
                                changed = True

    return follow


# ---------- PARSE TABLE ----------
def build_parse_table(grammar, first, follow):
    table = defaultdict(dict)

    for nt in grammar:
        for prod in grammar[nt]:
            first_set = set()

            if prod == 'ε':
                first_set.add('ε')
            else:
                for ch in prod:
                    f = first[ch] if ch.isupper() else {ch}
                    first_set |= (f - {'ε'})
                    if 'ε' not in f:
                        break
                else:
                    first_set.add('ε')

            for terminal in first_set - {'ε'}:
                table[nt][terminal] = prod

            if 'ε' in first_set:
                for terminal in follow[nt]:
                    table[nt][terminal] = 'ε'

    return table


# ---------- STACK PARSER ----------
def parse_string(table, grammar, start):
    string = input("Enter string to parse: ") + "$"
    stack = ["$", start]
    i = 0

    print("\nStack\tInput\tAction")

    while stack:
        top = stack[-1]
        current = string[i]

        print(stack, "\t", string[i:])

        if top == current:
            stack.pop()
            i += 1
        elif top.isupper():
            if current in table[top]:
                stack.pop()
                production = table[top][current]
                if production != 'ε':
                    for sym in reversed(production):
                        stack.append(sym)
                print(top, "->", production)
            else:
                print("Reject")
                return
        else:
            print("Reject")
            return

        if stack == ["$"] and string[i] == "$":
            print("Accept")
            return


# ---------- MAIN ----------
grammar = input_grammar()

print("\nOriginal Grammar:")
for k,v in grammar.items():
    print(k,"->"," | ".join(v))

grammar = remove_left_recursion(grammar)
grammar = left_factoring(grammar)

print("\nGrammar after removing Left Recursion and Left Factoring:")
for k,v in grammar.items():
    print(k,"->"," | ".join(v))

first = compute_first(grammar)
follow = compute_follow(grammar, first, list(grammar.keys())[0])

print("\nFIRST:")
for k in first:
    print(k,":",first[k])

print("\nFOLLOW:")
for k in follow:
    print(k,":",follow[k])

table = build_parse_table(grammar, first, follow)

print("\nParsing Table:")
for nt in table:
    for t in table[nt]:
        print(f"M[{nt},{t}] = {nt}->{table[nt][t]}")

parse_string(table, grammar, list(grammar.keys())[0])