import time
import random
import statistics
import csv
import heapq
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple


# ============================================================
# Shared data model
# ============================================================

@dataclass
class ProductRecord:
    product_id: int
    name: str
    price: float
    quantity: int
    category: str


class HashIndex:
    def __init__(self):
        self.table = {}

    def insert(self, product):
        self.table[product.product_id] = product

    def search(self, product_id):
        return self.table.get(product_id)

    def update_quantity(self, product_id, quantity):
        if product_id in self.table:
            self.table[product_id].quantity = quantity
            return True
        return False


# ============================================================
# Phase 2 PoC version
# ============================================================

class SimpleNode:
    def __init__(self, key, product):
        self.key = key
        self.products = [product]
        self.left = None
        self.right = None


class SimpleTree:
    def __init__(self):
        self.root = None

    def insert(self, root, key, product):
        if root is None:
            return SimpleNode(key, product)

        if key < root.key:
            root.left = self.insert(root.left, key, product)
        elif key > root.key:
            root.right = self.insert(root.right, key, product)
        else:
            root.products.append(product)

        return root

    def search_category(self, root, key):
        while root:
            if key < root.key:
                root = root.left
            elif key > root.key:
                root = root.right
            else:
                return root.products
        return []


class NaiveHeap:
    def __init__(self):
        self.heap = []

    def push(self, product):
        heapq.heappush(self.heap, (product.quantity, product.product_id, product))

    def pop(self):
        if self.heap:
            return heapq.heappop(self.heap)[2]
        return None


class InventoryManagerPoC:
    def __init__(self, reorder_threshold=10):
        self.hash_index = HashIndex()
        self.category_tree = SimpleTree()
        self.reorder_heap = NaiveHeap()
        self.reorder_threshold = reorder_threshold

    def add_product(self, product):
        self.hash_index.insert(product)
        self.category_tree.root = self.category_tree.insert(
            self.category_tree.root,
            product.category,
            product
        )
        if product.quantity < self.reorder_threshold:
            self.reorder_heap.push(product)

    def get_product(self, product_id):
        return self.hash_index.search(product_id)

    def get_products_by_category(self, category):
        return self.category_tree.search_category(self.category_tree.root, category)

    def update_quantity(self, product_id, quantity):
        updated = self.hash_index.update_quantity(product_id, quantity)
        if not updated:
            return False

        product = self.hash_index.search(product_id)
        if product and product.quantity < self.reorder_threshold:
            self.reorder_heap.push(product)

        return True

    def pop_reorder(self):
        return self.reorder_heap.pop()


# ============================================================
# Phase 3 optimized version
# ============================================================

class AVLNode:
    def __init__(self, key, product):
        self.key = key
        self.products = [product]
        self.left = None
        self.right = None
        self.height = 1


class AVLTree:
    def __init__(self):
        self.root = None

    def _height(self, node):
        return 0 if node is None else node.height

    def _update_height(self, node):
        node.height = 1 + max(self._height(node.left), self._height(node.right))

    def _balance_factor(self, node):
        if node is None:
            return 0
        return self._height(node.left) - self._height(node.right)

    def _rotate_right(self, y):
        x = y.left
        t2 = x.right if x else None

        x.right = y
        y.left = t2

        self._update_height(y)
        self._update_height(x)
        return x

    def _rotate_left(self, x):
        y = x.right
        t2 = y.left if y else None

        y.left = x
        x.right = t2

        self._update_height(x)
        self._update_height(y)
        return y

    def insert(self, root, key, product):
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

        if balance > 1 and key < root.left.key:
            return self._rotate_right(root)

        if balance < -1 and key > root.right.key:
            return self._rotate_left(root)

        if balance > 1 and key > root.left.key:
            root.left = self._rotate_left(root.left)
            return self._rotate_right(root)

        if balance < -1 and key < root.right.key:
            root.right = self._rotate_right(root.right)
            return self._rotate_left(root)

        return root

    def search_category(self, root, key):
        while root:
            if key < root.key:
                root = root.left
            elif key > root.key:
                root = root.right
            else:
                return root.products
        return []


class ReorderHeap:
    def __init__(self):
        self.heap = []
        self.current_entries = {}
        self.version = 0

    def push_or_update(self, product):
        self.version += 1
        entry = (product.quantity, product.product_id, self.version, product)
        self.current_entries[product.product_id] = (product.quantity, self.version)
        heapq.heappush(self.heap, entry)

    def pop(self):
        while self.heap:
            quantity, product_id, version, product = heapq.heappop(self.heap)
            if self.current_entries.get(product_id) == (quantity, version):
                del self.current_entries[product_id]
                return product
        return None


class InventoryManagerOptimized:
    def __init__(self, reorder_threshold=10):
        self.hash_index = HashIndex()
        self.category_tree = AVLTree()
        self.reorder_heap = ReorderHeap()
        self.reorder_threshold = reorder_threshold

    def add_product(self, product):
        self.hash_index.insert(product)
        self.category_tree.root = self.category_tree.insert(
            self.category_tree.root,
            product.category,
            product
        )
        if product.quantity < self.reorder_threshold:
            self.reorder_heap.push_or_update(product)

    def get_product(self, product_id):
        return self.hash_index.search(product_id)

    def get_products_by_category(self, category):
        return self.category_tree.search_category(self.category_tree.root, category)

    def update_quantity(self, product_id, quantity):
        updated = self.hash_index.update_quantity(product_id, quantity)
        if not updated:
            return False

        product = self.hash_index.search(product_id)
        if product and product.quantity < self.reorder_threshold:
            self.reorder_heap.push_or_update(product)

        return True

    def pop_reorder(self):
        return self.reorder_heap.pop()


# ============================================================
# Dataset generator
# ============================================================

def generate_products(n, num_categories=50, seed=42):
    rnd = random.Random(seed)
    categories = [f"Category_{i:02d}" for i in range(num_categories)]
    products = []

    for i in range(1, n + 1):
        products.append(
            ProductRecord(
                product_id=i,
                name=f"Product_{i}",
                price=round(rnd.uniform(5, 500), 2),
                quantity=rnd.randint(1, 100),
                category=categories[rnd.randrange(num_categories)]
            )
        )

    return products


# ============================================================
# Benchmark logic
# ============================================================

def benchmark(manager_cls, sizes=(100, 1000, 5000, 10000), repeats=7):
    rows = []

    for n in sizes:
        results = {
            "insert": [],
            "lookup": [],
            "update": [],
            "category": [],
            "reorder_pop": []
        }

        for r in range(repeats):
            rnd = random.Random(1000 + n + r)
            products = generate_products(n, seed=42 + r)
            manager = manager_cls()

            # Insert benchmark
            t0 = time.perf_counter()
            for product in products:
                manager.add_product(product)
            results["insert"].append(time.perf_counter() - t0)

            # Lookup benchmark
            lookup_ids = [rnd.randint(1, n) for _ in range(min(200, n))]
            t0 = time.perf_counter()
            for pid in lookup_ids:
                manager.get_product(pid)
            results["lookup"].append(time.perf_counter() - t0)

            # Update benchmark
            update_ids = [rnd.randint(1, n) for _ in range(min(200, n))]
            t0 = time.perf_counter()
            for pid in update_ids:
                manager.update_quantity(pid, rnd.randint(1, 9))
            results["update"].append(time.perf_counter() - t0)

            # Category retrieval benchmark
            categories = [f"Category_{i:02d}" for i in range(10)]
            t0 = time.perf_counter()
            for category in categories * 20:
                manager.get_products_by_category(category)
            results["category"].append(time.perf_counter() - t0)

            # Reorder pop benchmark
            t0 = time.perf_counter()
            for _ in range(min(50, n)):
                manager.pop_reorder()
            results["reorder_pop"].append(time.perf_counter() - t0)

        row = {"size": n}
        for metric, values in results.items():
            row[metric] = statistics.mean(values)
        rows.append(row)

    return rows


# ============================================================
# Main
# ============================================================

def main():
    poc_results = benchmark(InventoryManagerPoC)
    optimized_results = benchmark(InventoryManagerOptimized)

    # Write results to CSV
    with open("phase3_benchmark_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "version",
            "size",
            "insert",
            "lookup",
            "update",
            "category",
            "reorder_pop"
        ])

        for row in poc_results:
            writer.writerow([
                "PoC",
                row["size"],
                row["insert"],
                row["lookup"],
                row["update"],
                row["category"],
                row["reorder_pop"]
            ])

        for row in optimized_results:
            writer.writerow([
                "Optimized",
                row["size"],
                row["insert"],
                row["lookup"],
                row["update"],
                row["category"],
                row["reorder_pop"]
            ])

    print("Benchmark results written to phase3_benchmark_results.csv")
    print()

    print("Summary (times in milliseconds):")
    for poc_row, opt_row in zip(poc_results, optimized_results):
        print(f"Dataset size: {poc_row['size']}")
        print(f"  Insert   -> PoC: {poc_row['insert'] * 1000:.4f} ms | Optimized: {opt_row['insert'] * 1000:.4f} ms")
        print(f"  Lookup   -> PoC: {poc_row['lookup'] * 1000:.4f} ms | Optimized: {opt_row['lookup'] * 1000:.4f} ms")
        print(f"  Update   -> PoC: {poc_row['update'] * 1000:.4f} ms | Optimized: {opt_row['update'] * 1000:.4f} ms")
        print(f"  Category -> PoC: {poc_row['category'] * 1000:.4f} ms | Optimized: {opt_row['category'] * 1000:.4f} ms")
        print(f"  Reorder  -> PoC: {poc_row['reorder_pop'] * 1000:.4f} ms | Optimized: {opt_row['reorder_pop'] * 1000:.4f} ms")
        print()


if __name__ == "__main__":
    main()