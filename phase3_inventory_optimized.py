import heapq
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple


@dataclass
class ProductRecord:
    """
    Represents a single product in the inventory system.
    """
    product_id: int
    name: str
    price: float
    quantity: int
    category: str

    def __repr__(self) -> str:
        return f"{self.name} (Qty: {self.quantity})"


class HashIndex:
    """
    Hash-based index for O(1) average-case product lookup.
    """

    def __init__(self) -> None:
        self.table: Dict[int, ProductRecord] = {}

    def insert(self, product: ProductRecord) -> None:
        self.table[product.product_id] = product

    def search(self, product_id: int) -> Optional[ProductRecord]:
        return self.table.get(product_id)

    def update_quantity(self, product_id: int, quantity: int) -> bool:
        if product_id in self.table:
            self.table[product_id].quantity = quantity
            return True
        return False


class AVLNode:
    """
    AVL node storing products grouped by category.
    """

    def __init__(self, key: str, product: ProductRecord) -> None:
        self.key = key
        self.products: List[ProductRecord] = [product]
        self.left: Optional["AVLNode"] = None
        self.right: Optional["AVLNode"] = None
        self.height = 1


class AVLTree:
    """
    Self-balancing AVL tree used to organize products by category.
    """

    def __init__(self) -> None:
        self.root: Optional[AVLNode] = None

    def _height(self, node: Optional[AVLNode]) -> int:
        return 0 if node is None else node.height

    def _update_height(self, node: AVLNode) -> None:
        node.height = 1 + max(self._height(node.left), self._height(node.right))

    def _balance_factor(self, node: Optional[AVLNode]) -> int:
        if node is None:
            return 0
        return self._height(node.left) - self._height(node.right)

    def _rotate_right(self, y: AVLNode) -> AVLNode:
        x = y.left
        t2 = x.right if x else None

        x.right = y
        y.left = t2

        self._update_height(y)
        self._update_height(x)
        return x

    def _rotate_left(self, x: AVLNode) -> AVLNode:
        y = x.right
        t2 = y.left if y else None

        y.left = x
        x.right = t2

        self._update_height(x)
        self._update_height(y)
        return y

    def insert(self, root: Optional[AVLNode], key: str, product: ProductRecord) -> AVLNode:
        if root is None:
            return AVLNode(key, product)

        if key < root.key:
            root.left = self.insert(root.left, key, product)
        elif key > root.key:
            root.right = self.insert(root.right, key, product)
        else:
            root.products.append(product)
            return root

        self._update_height(root)
        balance = self._balance_factor(root)

        # Left Left
        if balance > 1 and key < root.left.key:
            return self._rotate_right(root)

        # Right Right
        if balance < -1 and key > root.right.key:
            return self._rotate_left(root)

        # Left Right
        if balance > 1 and key > root.left.key:
            root.left = self._rotate_left(root.left)
            return self._rotate_right(root)

        # Right Left
        if balance < -1 and key < root.right.key:
            root.right = self._rotate_right(root.right)
            return self._rotate_left(root)

        return root

    def search_category(self, root: Optional[AVLNode], key: str) -> List[ProductRecord]:
        while root is not None:
            if key < root.key:
                root = root.left
            elif key > root.key:
                root = root.right
            else:
                return root.products
        return []


class ReorderHeap:
    """
    Optimized priority queue that supports stable updates.

    This structure keeps track of the most recent entry for a product.
    Older heap entries remain in the heap but are ignored when popped.
    """

    def __init__(self) -> None:
        self.heap: List[Tuple[int, int, int, ProductRecord]] = []
        self.current_entries: Dict[int, Tuple[int, int]] = {}
        self.version = 0

    def push_or_update(self, product: ProductRecord) -> None:
        self.version += 1
        entry = (product.quantity, product.product_id, self.version, product)
        self.current_entries[product.product_id] = (product.quantity, self.version)
        heapq.heappush(self.heap, entry)

    def pop(self) -> Optional[ProductRecord]:
        while self.heap:
            quantity, product_id, version, product = heapq.heappop(self.heap)
            if self.current_entries.get(product_id) == (quantity, version):
                del self.current_entries[product_id]
                return product
        return None


class InventoryManager:
    """
    Coordinates all optimized data structures.
    """

    def __init__(self, reorder_threshold: int = 10) -> None:
        self.hash_index = HashIndex()
        self.category_tree = AVLTree()
        self.reorder_heap = ReorderHeap()
        self.reorder_threshold = reorder_threshold

    def add_product(self, product: ProductRecord) -> None:
        self.hash_index.insert(product)
        self.category_tree.root = self.category_tree.insert(
            self.category_tree.root,
            product.category,
            product
        )

        if product.quantity < self.reorder_threshold:
            self.reorder_heap.push_or_update(product)

    def get_product(self, product_id: int) -> Optional[ProductRecord]:
        return self.hash_index.search(product_id)

    def get_products_by_category(self, category: str) -> List[ProductRecord]:
        return self.category_tree.search_category(self.category_tree.root, category)

    def update_quantity(self, product_id: int, quantity: int) -> bool:
        updated = self.hash_index.update_quantity(product_id, quantity)
        if not updated:
            return False

        product = self.hash_index.search(product_id)
        if product and product.quantity < self.reorder_threshold:
            self.reorder_heap.push_or_update(product)
        return True

    def pop_reorder(self) -> Optional[ProductRecord]:
        return self.reorder_heap.pop()


def demo() -> None:
    """
    Simple demonstration of the optimized Phase 3 system.
    """
    manager = InventoryManager(reorder_threshold=10)

    p1 = ProductRecord(1, "Laptop", 1200.00, 5, "Electronics")
    p2 = ProductRecord(2, "Headphones", 150.00, 20, "Electronics")
    p3 = ProductRecord(3, "Coffee Maker", 80.00, 3, "Home")
    p4 = ProductRecord(4, "Keyboard", 60.00, 8, "Electronics")

    manager.add_product(p1)
    manager.add_product(p2)
    manager.add_product(p3)
    manager.add_product(p4)

    print("Product lookup:")
    print(manager.get_product(1))
    print()

    print("Products in Electronics:")
    print(manager.get_products_by_category("Electronics"))
    print()

    manager.update_quantity(2, 4)

    print("Next item to reorder:")
    print(manager.pop_reorder())


if __name__ == "__main__":
    demo()