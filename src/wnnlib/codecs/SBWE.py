import argparse
import heapq
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import logsumexp

class SBWE():
	"""Create and look up Sparse Binary Word Embeddings (SBWE).

	Use load_checkpoint() to encode dense vectors with a trained SBWE
	Top-K encoder. Use load() to populate the vocabulary for word lookup, decoding,
	nearest-neighbor search, and visualization. The two operations are
	independent. Encoding a file leaves the vocabulary unchanged.

	Attributes:
	    vectors (dict[str, numpy.ndarray]): Loaded word vectors, initially empty.
	    hdim (int or None): Width of each loaded vector, or None before load().
	    total (int or None): Number of unique loaded words, or None before load().
	    words (tuple): Vocabulary in matrix row order, stable until the next load.
	    word_to_id (dict): Exact spelling to row index, including duplicate codes.

	Example:
	    codec = SBWE()
	    codec.load_checkpoint("encoder.pt")
	    codec.encode_file("glove.txt", "codes.txt")
	    codec.load("codes.txt", binary=True)
	    codes = codec.encode_words(["river", "bank"])
	    word = codec.decode(codes[0])
	"""
	def __init__(self):
		"""Initialize an empty vocabulary with no encoder loaded."""
		self.vectors = {}
		self.words = ()
		self.word_to_id = {}
		self._embedding_matrix = None
		self._words_by_code = None
		self.hdim = None
		self.total = None
		self._encoder = None

	def load_checkpoint(self, filename):
		"""Load a trained SBWE Top-K encoder on the CPU using PyTorch.

		Args:
		    filename (str or Path): Path to a binary-topk-validation-v2 checkpoint.

		Raises:
		    ValueError: The checkpoint version is unsupported or the active
		        bit count falls outside the encoder's output width.
		"""
		import torch

		path = Path(filename).resolve()
		checkpoint = torch.load(path, map_location="cpu", weights_only=True)
		if checkpoint.get("version") != "binary-topk-validation-v2":
			raise ValueError("Expected a binary-topk-validation-v2 SBWE checkpoint.")
		state = checkpoint["model_state_dict"]
		weight = state["encoder.0.weight"]
		bias = state["encoder.0.bias"]
		k = int(weight.shape[0] * (1.0 - checkpoint["config"]["sparsity"]))
		if not 0 <= k <= weight.shape[0]:
			raise ValueError(f"Invalid active bit count in checkpoint: {k}")
		self._encoder = weight, bias, k
		self._checkpoint_path = path

	def encode_dense(self, vectors):
		"""Encode dense vectors with the loaded SBWE encoder.

		Args:
		    vectors (array-like): Finite coordinates of shape (D,) or (N, D),
		        where D is the encoder's input width and N is the batch size.

		Returns:
		    numpy.ndarray: A uint8 array of shape (H,) or (N, H), where H is
		        the output width. Each vector has ones at the k highest linear
		        scores and zeros elsewhere. The checkpoint determines k as
		        int(H * (1 - sparsity)).

		Raises:
		    ValueError: No checkpoint is loaded, the shape is incompatible,
		        or a coordinate is nonfinite.
		"""
		if self._encoder is None:
			raise ValueError("Load a SBWE checkpoint before encoding dense vectors.")
		import torch

		weight, bias, k = self._encoder
		with torch.inference_mode():
			dense = torch.as_tensor(vectors, dtype=weight.dtype, device="cpu")
			if dense.ndim not in (1, 2) or dense.shape[-1] != weight.shape[1]:
				raise ValueError(f"Expected vectors with {weight.shape[1]} coordinates.")
			if not torch.isfinite(dense).all():
				raise ValueError("Dense vectors must contain finite coordinates.")
			scores = torch.nn.functional.linear(dense, weight, bias)
			indices = scores.topk(k, dim=-1).indices
			bits = torch.zeros_like(scores, dtype=torch.uint8).scatter_(-1, indices, 1)
			return bits.numpy()

	def encode_file(self, input_file, output_file, batch_size=512):
		"""Convert a GloVe text file to sparse binary codes in input order.

		Args:
		    input_file (str or Path): Headerless UTF-8 file with one word and
		        its whitespace-separated dense coordinates per nonblank line.
		    output_file (str or Path): UTF-8 destination for each word followed
		        by space-separated bits. Replaced only after successful encoding.
		    batch_size (int): Maximum vectors per batch. Defaults to 512.

		Returns:
		    int: Number of nonblank rows encoded.

		Raises:
		    ValueError: No checkpoint is loaded, the batch size is nonpositive,
		        the destination matches the input or checkpoint, or the input
		        is empty or contains invalid vectors.
		"""
		if self._encoder is None:
			raise ValueError("Load a SBWE checkpoint before encoding a file.")
		if batch_size < 1:
			raise ValueError("Batch size must be positive.")
		source, output = Path(input_file), Path(output_file)
		if output.resolve() in (source.resolve(), self._checkpoint_path):
			raise ValueError("Output must differ from the input and checkpoint files.")

		input_dim = self._encoder[0].shape[1]
		words, vectors = [], []
		count = 0
		with source.open(encoding="utf-8") as rows, NamedTemporaryFile(
			mode="w", encoding="utf-8", dir=output.parent, delete=False
		) as destination:
			temp_path = Path(destination.name)
			try:
				for line_number, line in enumerate(rows, start=1):
					fields = line.split()
					if not fields:
						continue
					if len(fields) != input_dim + 1:
						raise ValueError(f"{source}:{line_number}: expected a word and {input_dim} coordinates.")
					try:
						vector = [float(value) for value in fields[1:]]
					except ValueError as error:
						raise ValueError(f"{source}:{line_number}: invalid coordinate.") from error
					words.append(fields[0])
					vectors.append(vector)
					if len(words) == batch_size:
						self._write_batch(destination, words, vectors)
						count += len(words)
						words.clear()
						vectors.clear()
				if words:
					self._write_batch(destination, words, vectors)
					count += len(words)
				if not count:
					raise ValueError(f"{source}: no GloVe vectors found.")
				destination.close()
				temp_path.replace(output)
			finally:
				temp_path.unlink(missing_ok=True)
		return count

	def _write_batch(self, destination, words, vectors):
		"""Write one word and its space-separated bits per line."""
		for word, bits in zip(words, self.encode_dense(vectors)):
			destination.write(f"{word} {' '.join(map(str, bits.tolist()))}\n")

	def load(self, filename, *, binary=False):
		"""Replace the vocabulary with vectors from a UTF-8 text file.

		Each nonblank line must contain a word followed by whitespace-separated
		numeric values. All vectors must have the same width. For repeated words,
		the last vector wins.

		Args:
		    filename (str or Path): Path to the headerless vector file.
		    binary (bool): Require zeros and ones and store vectors as uint8.
		        The default (False) stores floats and prints a sparsity estimate
		        that assumes binary values.

		Raises:
		    ValueError: The file contains no vectors, a row has missing or invalid
		        values, vector widths differ, or binary validation fails.
		"""
		from tqdm import tqdm

		path = Path(filename)
		vectors = {}
		width = None
		with path.open("rb") as rows, tqdm(
			total=path.stat().st_size, desc=f"Loading {path.name}", unit="B", unit_scale=True,
		) as progress:
			for line_number, line in enumerate(rows, start=1):
				progress.update(len(line))
				fields = line.decode("utf-8").split()
				if not fields:
					continue
				word, *values = fields
				if not values or (width is not None and len(values) != width):
					raise ValueError(f"{filename}:{line_number}: inconsistent vector width.")
				try:
					vector = np.asarray(values, dtype=float)
				except ValueError as error:
					raise ValueError(f"{filename}:{line_number}: invalid vector value.") from error
				if binary:
					if not np.all((vector == 0) | (vector == 1)):
						raise ValueError(f"{filename}:{line_number}: expected only binary values (0 or 1).")
					vector = vector.astype(np.uint8)
				vectors[word] = vector
				width = len(values)

		if not vectors:
			raise ValueError(f"{filename}: no vectors found.")
		self.vectors = vectors
		self.words = tuple(vectors)
		self.word_to_id = {word: i for i, word in enumerate(self.words)}
		self._embedding_matrix = None
		self._words_by_code = None
		self.total = len(vectors)
		self.hdim = width
		if not binary:
			ones = sum(vector.sum() for vector in vectors.values())
			print("Sparsity =", 100. * (1. - ones / (self.total * self.hdim)))
			print("done loading vectors")

	@property
	def embedding_matrix(self):
		"""Build the binary CSR matrix once per vocabulary, without a dense copy.

		Rows follow words, including a separate row for each spelling of a
		shared code. Treat the matrix and loaded vectors as read-only.
		"""
		if not self.vectors:
			raise ValueError("Load a vocabulary before building the embedding matrix.")
		if self._embedding_matrix is None:
			indptr = np.empty(self.total + 1, dtype=np.int64)
			indptr[0] = 0
			for row, vector in enumerate(self.vectors.values()):
				if not np.all((vector == 0) | (vector == 1)):
					raise ValueError("Vocabulary scoring requires binary vectors.")
				indptr[row + 1] = indptr[row] + np.count_nonzero(vector)
			indices = np.empty(indptr[-1], dtype=np.int32)
			for row, vector in enumerate(self.vectors.values()):
				indices[indptr[row]:indptr[row + 1]] = np.flatnonzero(vector)
			self._embedding_matrix = csr_matrix(
				(np.ones(indices.size), indices, indptr), shape=(self.total, self.hdim)
			)
		return self._embedding_matrix

	def score_vocabulary(self, log_odds, *, temperature=1.0, log_prior=None):
		"""Return normalized log word probabilities in vocabulary order.

		For independent Bernoulli bits the inactive-bit log likelihood is
		common to every candidate. Sum the active log odds, optionally add
		one log prior weight per word, then apply temperature and log-softmax.
		"""
		odds = np.asarray(log_odds, dtype=float)
		if odds.shape != (self.hdim,) or not np.isfinite(odds).all():
			raise ValueError("Expected one finite log odds value per bit.")
		if not np.isfinite(temperature) or temperature <= 0:
			raise ValueError("Temperature must be finite and positive.")
		scores = self.embedding_matrix @ odds
		if log_prior is not None:
			prior = np.asarray(log_prior, dtype=float)
			if prior.shape != scores.shape or not np.isfinite(prior).all():
				raise ValueError("Expected one finite log prior weight per word.")
			scores += prior
		scores /= temperature
		scores -= logsumexp(scores)
		return scores

	def _encode(self, word):
		"""Try the exact word, then its lowercase form, returning None if absent."""
		vector = self.vectors.get(word)
		return self.vectors.get(word.lower()) if vector is None else vector

	def encode_words(self, words):
		"""Look up pretokenized words in the loaded vocabulary.

		Args:
		    words (iterable of str): Words to match exactly, then in lowercase.

		Returns:
		    list: One stored NumPy array or None per word, in input order.
		        Missing words retain their positions. Arrays are shared with
		        the vocabulary.
		"""
		return [self._encode(word) for word in words]

	def decode(self, vector):
		"""Recover the first vocabulary word with exactly this binary code.

		Args:
		    vector (array-like): One vector of length hdim containing zeros
		        and ones. Boolean vectors are also accepted.

		Returns:
		    str or None: The first matching word in vocabulary order, or
		        None if the code is absent. Shared codes cannot uniquely
		        identify the original word.

		Raises:
		    ValueError: No vocabulary is loaded, the vector has the wrong
		        shape, or the input or vocabulary contains nonbinary values.

		The first call builds a compact reverse index. Use load() to replace
		the vocabulary, since in-place edits bypass index invalidation.
		"""
		if not self.vectors:
			raise ValueError("Load a vocabulary before decoding.")
		bits = np.asarray(vector)
		if bits.shape != (self.hdim,):
			raise ValueError(f"Expected one vector of length {self.hdim}.")
		if bits.dtype.kind not in "buif" or not np.all((bits == 0) | (bits == 1)):
			raise ValueError("Expected only binary values (0 or 1).")

		if self._words_by_code is None:
			index = {}
			for word, code in self.vectors.items():
				# Only binary=True loads are already validated and stored as uint8.
				if code.dtype != np.uint8 and not np.all((code == 0) | (code == 1)):
					raise ValueError("Decoding requires a binary vocabulary.")
				index.setdefault(np.packbits(code.astype(bool, copy=False)).tobytes(), word)
			self._words_by_code = index

		return self._words_by_code.get(np.packbits(bits.astype(bool, copy=False)).tobytes())

	def encode(self, text):
		"""Lowercase text and tokenize it with NLTK before lookup.

		Args:
		    text (str): Input text. Requires NLTK's word_tokenize resources.

		Returns:
		    list: A stored NumPy array or None for each token, including
		        punctuation tokens.
		"""
		from nltk.tokenize import word_tokenize

		tokens = word_tokenize(text.lower())

		return self.encode_words(tokens)

	def find_k_closest_words(self, target_word, k):
		"""Rank vocabulary entries by Hamming distance from a target word.

		Args:
		    target_word (str): A single token present in lowercase in the vocabulary.
		    k (int): Maximum number of neighbors, including the target itself.

		Returns:
		    tuple: Three parallel lists of words, vectors, and integer distances,
		        sorted by increasing number of differing coordinates. Returns
		        an empty list if k is zero or the vocabulary is empty.
		"""

		# Encode the target word
		target_embed = self.encode(target_word)

		# Safeguard to prevent looking for more items than exist
		k = min(k, len(self.vectors))
		if k == 0:
			return []
	
		# Use heapq.nsmallest to find the closest values efficiently.
		# The 'key' argument defines the custom sorting logic: absolute difference from the target.
		closest_items = heapq.nsmallest(
			k, 
			self.vectors.items(), 
			key=lambda item: abs(np.count_nonzero(target_embed != item[1]))
		)

		closest_words = [item[0] for item in closest_items]

		closest_vectors = [item[1] for item in closest_items]

		closest_distances = [int(np.count_nonzero(target_embed != item[1])) for item in closest_items]
		
		return closest_words, closest_vectors, closest_distances

	def text_to_image(self, text):
		"""Render token vectors in text order as a black-and-white image.

		Args:
		    text (str): Text whose lowercase NLTK tokens all have stored vectors.

		Returns:
		    PIL.Image.Image: A mode-1 image built from stacked token vectors.
		        Use multiple tokens and a vector width greater than one so
		        the array remains two-dimensional after squeezing.
		"""
		from PIL import Image

		# Encode text
		sparse_vectors = self.encode(text)
		
		# Stack the row vectors vertically into a 2D NumPy array
		image_array = np.vstack(sparse_vectors)

		# Remove extra dimensions of size 1 (fixes the (1, 1) shape issue)
		image_array = np.squeeze(image_array)
		
		# Convert from int64 (<i8) to uint8
		image_array = image_array.astype(np.bool)

		# Convert the NumPy array to a PIL Image
		img = Image.fromarray(image_array, mode='1')  # '1' for BW, 'L' for grayscale, 'RGB' for color

		return img

	def corpus_to_image(self):
		"""Render the loaded vocabulary in dictionary insertion order.

		Returns:
		    PIL.Image.Image: A mode-1 image built from stacked word vectors.
		        Use multiple words and a vector width greater than one so
		        the array remains two-dimensional after squeezing.
		"""
		from PIL import Image

		# Collect the vectors
		sparse_vectors = [vector for vector in self.vectors.values()]
		# Stack the row vectors vertically into a 2D NumPy array
		image_array = np.vstack(sparse_vectors)

		# Remove extra dimensions of size 1 (fixes the (1, 1) shape issue)
		image_array = np.squeeze(image_array)
		
		# Convert from int64 (<i8) to uint8
		image_array = image_array.astype(np.bool)

		# Convert the NumPy array to a PIL Image
		img = Image.fromarray(image_array, mode='1')  # '1' for BW, 'L' for grayscale, 'RGB' for color

		return img


if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Encode GloVe vectors or look up preloaded SBWE codes.")
	source = parser.add_mutually_exclusive_group(required=True)
	source.add_argument("--checkpoint", help="SBWE Top-K checkpoint (.pt)")
	source.add_argument("--sparse-vectors", help="Preload word-prefixed binary vectors from a text file")
	parser.add_argument("--input", help="Dense GloVe text file")
	parser.add_argument("--output", help="Output text file for dense conversion")
	parser.add_argument("--batch-size", type=int, default=512)
	parser.add_argument("--words", nargs="+", help="Words to look up in the preloaded file")
	args = parser.parse_args()
	codec = SBWE()
	try:
		if args.sparse_vectors:
			if not args.words or args.input is not None or args.output is not None:
				parser.error("--sparse-vectors requires --words and cannot be used with --input or --output")
			codec.load(args.sparse_vectors, binary=True)
			codes = codec.encode_words(args.words)
			missing = [word for word, code in zip(args.words, codes) if code is None]
			if missing:
				parser.exit(1, f"Words absent from the sparse vector file: {', '.join(missing)}\n")
			for word, code in zip(args.words, codes):
				print(word, *code.tolist())
		else:
			if args.input is None or args.output is None or args.words is not None:
				parser.error("--checkpoint requires --input and --output and cannot be used with --words")
			codec.load_checkpoint(args.checkpoint)
			count = codec.encode_file(args.input, args.output, args.batch_size)
			print(f"Encoded {count:,} vectors into {args.output}")
	except (OSError, ValueError) as error:
		parser.exit(1, f"{error}\n")
