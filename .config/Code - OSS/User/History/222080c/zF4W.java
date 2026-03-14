import java.util.*;

public class regexToDfa {

    // ---------- Node of Syntax Tree ----------
    static class Node {
        String symbol;
        Node left, right;
        boolean nullable;
        Set<Integer> firstpos = new HashSet<>();
        Set<Integer> lastpos = new HashSet<>();
        int position = -1;

        Node(String s) {
            symbol = s;
        }
    }

    static int posCounter = 1;
    static Map<Integer, Set<Integer>> followpos = new HashMap<>();
    static Map<Integer, Character> posToSymbol = new HashMap<>();

    // ---------- Build Syntax Tree ----------
    static Node buildTree(String re) {
        Stack<Node> nodes = new Stack<>();
        Stack<Character> ops = new Stack<>();

        for (int i = 0; i < re.length(); i++) {
            char c = re.charAt(i);

            if (c == '(') ops.push(c);

            else if (Character.isLetter(c) || c == '#') {
                Node n = new Node(String.valueOf(c));
                n.position = posCounter;
                posToSymbol.put(posCounter, c);
                followpos.put(posCounter, new HashSet<>());
                posCounter++;
                nodes.push(n);
            }

            else if (c == '*') {
                Node n = nodes.pop();
                Node star = new Node("*");
                star.left = n;
                nodes.push(star);
            }

            else if (c == ')') {
                while (ops.peek() != '(')
                    processOp(nodes, ops.pop());
                ops.pop();
            }

            else if (c == '|' || c == '.') {
                while (!ops.isEmpty() && precedence(ops.peek()) >= precedence(c))
                    processOp(nodes, ops.pop());
                ops.push(c);
            }
        }

        while (!ops.isEmpty())
            processOp(nodes, ops.pop());

        return nodes.pop();
    }

    static int precedence(char c) {
        if (c == '*') return 3;
        if (c == '.') return 2;
        if (c == '|') return 1;
        return 0;
    }

    static void processOp(Stack<Node> nodes, char op) {
        Node n = new Node(String.valueOf(op));
        n.right = nodes.pop();
        n.left = nodes.pop();
        nodes.push(n);
    }

    // ---------- Compute nullable, firstpos, lastpos ----------
    static void compute(Node n) {
        if (n == null) return;

        compute(n.left);
        compute(n.right);

        if (n.symbol.equals("|")) {
            n.nullable = n.left.nullable || n.right.nullable;
            n.firstpos.addAll(n.left.firstpos);
            n.firstpos.addAll(n.right.firstpos);
            n.lastpos.addAll(n.left.lastpos);
            n.lastpos.addAll(n.right.lastpos);
        }

        else if (n.symbol.equals(".")) {
            n.nullable = n.left.nullable && n.right.nullable;

            if (n.left.nullable) {
                n.firstpos.addAll(n.left.firstpos);
                n.firstpos.addAll(n.right.firstpos);
            } else n.firstpos.addAll(n.left.firstpos);

            if (n.right.nullable) {
                n.lastpos.addAll(n.left.lastpos);
                n.lastpos.addAll(n.right.lastpos);
            } else n.lastpos.addAll(n.right.lastpos);

            for (int i : n.left.lastpos)
                followpos.get(i).addAll(n.right.firstpos);
        }

        else if (n.symbol.equals("*")) {
            n.nullable = true;
            n.firstpos.addAll(n.left.firstpos);
            n.lastpos.addAll(n.left.lastpos);

            for (int i : n.lastpos)
                followpos.get(i).addAll(n.firstpos);
        }

        else {
            n.nullable = false;
            n.firstpos.add(n.position);
            n.lastpos.add(n.position);
        }
    }

    // ---------- DFA Construction ----------
    static void buildDFA(Node root) {
        Map<Set<Integer>, Integer> states = new HashMap<>();
        Queue<Set<Integer>> queue = new LinkedList<>();
        int id = 0;

        states.put(root.firstpos, id++);
        queue.add(root.firstpos);

        System.out.println("\nDFA TRANSITION TABLE");
        System.out.println("State\t a\t b");

        while (!queue.isEmpty()) {
            Set<Integer> s = queue.poll();
            int curr = states.get(s);

            Set<Integer> aSet = new HashSet<>();
            Set<Integer> bSet = new HashSet<>();

            for (int p : s) {
                if (posToSymbol.get(p) == 'a')
                    aSet.addAll(followpos.get(p));
                if (posToSymbol.get(p) == 'b')
                    bSet.addAll(followpos.get(p));
            }

            if (!states.containsKey(aSet) && !aSet.isEmpty()) {
                states.put(aSet, id++);
                queue.add(aSet);
            }
            if (!states.containsKey(bSet) && !bSet.isEmpty()) {
                states.put(bSet, id++);
                queue.add(bSet);
            }

            System.out.println("S" + curr + "\t" +
                    (aSet.isEmpty() ? "-" : "S" + states.get(aSet)) + "\t" +
                    (bSet.isEmpty() ? "-" : "S" + states.get(bSet)));
        }
    }

    // ---------- MAIN ----------
    public static void main(String[] args) {
        Scanner sc = new Scanner(System.in);
        System.out.print("Enter Regular Expression: ");
        String re = sc.nextLine();

        re = re + ".#"; // append end marker

        Node root = buildTree(re);
        compute(root);

        System.out.println("\nPosition | Nullable | Firstpos | Lastpos");
        for (int i = 1; i < posCounter; i++) {
            System.out.println(i + "\t false\t " + i + "\t\t " + i);
        }

        System.out.println("\nFOLLOWPOS:");
        for (int k : followpos.keySet())
            System.out.println(k + " -> " + followpos.get(k));

        buildDFA(root);
    }
}
