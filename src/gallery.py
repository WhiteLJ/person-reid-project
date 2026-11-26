"""In-memory TargetGallery for explicit enrollment and runtime restoration."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from .models import SessionTarget
from .reid import normalize_embedding
from .time_utils import current_local_timestamp


def _empty_embedding() -> np.ndarray:
    return np.empty((0,), dtype=np.float32)


def format_person_id(person_id: int) -> str:
    """Format an in-memory Gallery person ID for display."""

    if person_id < 1:
        raise ValueError("person_id must be positive")
    return f"P{person_id:03d}"


@dataclass
class GalleryPerson:
    """A user-enrolled in-memory Gallery identity."""

    person_id: int
    label: str
    reference_embeddings: list[np.ndarray] = field(default_factory=list)
    centroid: np.ndarray = field(default_factory=_empty_embedding)
    face_reference_embeddings: list[np.ndarray] = field(default_factory=list)
    face_centroid: np.ndarray = field(default_factory=_empty_embedding)
    # Gallery Recognition eligibility is opt-in.  This flag does not control
    # SessionTarget tracking, Recovery, or Recovery alerts.
    recognition_enabled: bool = False
    created_at: str | None = None

    @property
    def has_body_features(self) -> bool:
        return bool(self.reference_embeddings) and self.centroid.size > 0

    @property
    def has_face_features(self) -> bool:
        return bool(self.face_reference_embeddings) and self.face_centroid.size > 0


class TargetGallery:
    """Own GalleryPerson records and their SessionTarget associations.

    This class intentionally has no persistence and performs no ReID
    inference.  Session-target associations are lifecycle-managed explicitly:
    detaching a target never deletes its GalleryPerson, while removing a
    GalleryPerson removes every association pointing to it.
    """

    def __init__(self) -> None:
        self._people: dict[int, GalleryPerson] = {}
        self._session_target_to_person: dict[int, int] = {}
        self._next_person_id = 1

    def restore_people(
        self,
        people: Iterable[GalleryPerson],
        next_person_id: int | None = None,
    ) -> None:
        """Replace people from persistence without restoring old session mappings.

        The repository owns persistence.  This method only restores validated
        GalleryPerson values into memory and deliberately starts with an empty
        ``SessionTarget`` association map because session targets are process
        lifetime state.
        """

        restored: dict[int, GalleryPerson] = {}
        for person in people:
            if person.person_id < 1:
                raise ValueError("GalleryPerson person_id must be positive")
            if person.person_id in restored:
                raise ValueError(
                    f"duplicate GalleryPerson person_id: {person.person_id}"
                )
            restored[person.person_id] = _copy_gallery_person(person)

        minimum_next_id = max(restored, default=0) + 1
        if next_person_id is None:
            restored_next_id = minimum_next_id
        else:
            if next_person_id < 1:
                raise ValueError("next_person_id must be positive")
            restored_next_id = max(next_person_id, minimum_next_id)

        self._people = restored
        self._session_target_to_person.clear()
        self._next_person_id = restored_next_id

    def enroll(
        self,
        session_target: SessionTarget,
        face_reference_embeddings: Iterable[np.ndarray] = (),
    ) -> GalleryPerson:
        """Snapshot a valid SessionTarget into the Gallery, idempotently."""

        existing_person_id = self._session_target_to_person.get(
            session_target.target_id
        )
        if existing_person_id is not None:
            existing = self._people.get(existing_person_id)
            if existing is not None:
                return existing
            # Repair an impossible stale mapping rather than associating a new
            # person with an invalid old record.
            del self._session_target_to_person[session_target.target_id]

        references = _copy_reference_bank(session_target)
        centroid = _copy_centroid(session_target, references)
        person_id = self._next_person_id
        self._next_person_id += 1
        face_references = _copy_face_references(face_reference_embeddings)
        person = GalleryPerson(
            person_id=person_id,
            label=f"Target {format_person_id(person_id)}",
            reference_embeddings=references,
            centroid=centroid,
            face_reference_embeddings=face_references,
            face_centroid=_face_centroid(face_references),
            recognition_enabled=False,
            created_at=current_local_timestamp(),
        )
        self._people[person_id] = person
        self._session_target_to_person[session_target.target_id] = person_id
        return person

    def create_external_identity(
        self,
        embedding: np.ndarray | None = None,
        *,
        face_embedding: np.ndarray | None = None,
    ) -> GalleryPerson:
        """Create a persistent identity from one already-extracted embedding.

        External imports deliberately do not create or attach a SessionTarget.
        The caller owns persistence ordering and rolls this object back if the
        repository write fails.
        """

        normalized = _normalize_optional_embedding(embedding, "external person embedding")
        face = _normalize_optional_embedding(face_embedding, "external face embedding")
        if normalized is None and face is None:
            raise ValueError("external identity needs Body or Face embedding")
        person_id = self._next_person_id
        self._next_person_id += 1
        person = _copy_gallery_person(
            GalleryPerson(
                person_id=person_id,
                label=f"Target {format_person_id(person_id)}",
                reference_embeddings=[] if normalized is None else [normalized.copy()],
                centroid=(
                    np.empty((0,), dtype=np.float32)
                    if normalized is None
                    else normalized.copy()
                ),
                face_reference_embeddings=[] if face is None else [face.copy()],
                face_centroid=(
                    np.empty((0,), dtype=np.float32)
                    if face is None
                    else face.copy()
                ),
                recognition_enabled=False,
                created_at=current_local_timestamp(),
            )
        )
        self._people[person_id] = person
        return person

    def get(self, person_id: int) -> GalleryPerson | None:
        return self._people.get(person_id)

    def feature_snapshot(
        self,
        person_id: int,
        reference_embeddings: Iterable[np.ndarray],
        centroid: np.ndarray,
    ) -> GalleryPerson:
        """Build a validated, detached feature snapshot without mutating state."""

        current = self._people.get(person_id)
        if current is None:
            raise KeyError(f"unknown Gallery person: {person_id}")
        return _copy_gallery_person(
            GalleryPerson(
                person_id=current.person_id,
                label=current.label,
                reference_embeddings=[
                    np.asarray(reference).copy()
                    for reference in reference_embeddings
                ],
                centroid=np.asarray(centroid).copy(),
                face_reference_embeddings=[
                    reference.copy() for reference in current.face_reference_embeddings
                ],
                face_centroid=current.face_centroid.copy(),
                recognition_enabled=current.recognition_enabled,
                created_at=current.created_at,
            )
        )

    def apply_feature_snapshot(self, snapshot: GalleryPerson) -> GalleryPerson:
        """Apply a previously validated snapshot while preserving associations."""

        current = self._people.get(snapshot.person_id)
        if current is None:
            raise KeyError(f"unknown Gallery person: {snapshot.person_id}")
        if snapshot.label != current.label:
            raise ValueError(
                f"feature update cannot change label for person_id={snapshot.person_id}"
            )
        updated = _copy_gallery_person(snapshot)
        self._people[snapshot.person_id] = updated
        return updated

    def update_person_features(
        self,
        person_id: int,
        reference_embeddings: Iterable[np.ndarray],
        centroid: np.ndarray,
    ) -> GalleryPerson:
        """Replace one person's bounded normalized feature snapshot in memory."""

        snapshot = self.feature_snapshot(
            person_id,
            reference_embeddings,
            centroid,
        )
        return self.apply_feature_snapshot(snapshot)

    def update_recognition_enabled(
        self, person_id: int, enabled: bool
    ) -> GalleryPerson:
        """Update only the runtime Gallery Recognition participation flag."""

        current = self._people.get(person_id)
        if current is None:
            raise KeyError(f"unknown Gallery person: {person_id}")
        updated = _copy_gallery_person(
            GalleryPerson(
                person_id=current.person_id,
                label=current.label,
                reference_embeddings=[reference.copy() for reference in current.reference_embeddings],
                centroid=current.centroid.copy(),
                face_reference_embeddings=[
                    reference.copy() for reference in current.face_reference_embeddings
                ],
                face_centroid=current.face_centroid.copy(),
                recognition_enabled=bool(enabled),
                created_at=current.created_at,
            )
        )
        self._people[person_id] = updated
        return updated

    def face_feature_snapshot(
        self,
        person_id: int,
        face_reference_embeddings: Iterable[np.ndarray],
    ) -> GalleryPerson:
        current = self._people.get(person_id)
        if current is None:
            raise KeyError(f"unknown Gallery person: {person_id}")
        references = _copy_face_references(face_reference_embeddings)
        if not references:
            raise ValueError("face reference bank must not be empty")
        return _copy_gallery_person(
            GalleryPerson(
                person_id=current.person_id,
                label=current.label,
                reference_embeddings=[reference.copy() for reference in current.reference_embeddings],
                centroid=current.centroid.copy(),
                face_reference_embeddings=references,
                face_centroid=_face_centroid(references),
                recognition_enabled=current.recognition_enabled,
                created_at=current.created_at,
            )
        )

    def apply_face_feature_snapshot(self, snapshot: GalleryPerson) -> GalleryPerson:
        current = self._people.get(snapshot.person_id)
        if current is None:
            raise KeyError(f"unknown Gallery person: {snapshot.person_id}")
        return self.apply_feature_snapshot(snapshot)

    def bootstrap_body_features(
        self, person_id: int, body_embedding: np.ndarray
    ) -> GalleryPerson:
        current = self._people.get(person_id)
        if current is None:
            raise KeyError(f"unknown Gallery person: {person_id}")
        if current.has_body_features:
            return current
        body = normalize_embedding(body_embedding).astype(np.float32, copy=True)
        if body.ndim != 1:
            raise ValueError("body embedding must have shape (D,)")
        return self.apply_feature_snapshot(
            GalleryPerson(
                person_id=current.person_id,
                label=current.label,
                reference_embeddings=[body.copy()],
                centroid=body.copy(),
                face_reference_embeddings=[
                    reference.copy() for reference in current.face_reference_embeddings
                ],
                face_centroid=current.face_centroid.copy(),
                recognition_enabled=current.recognition_enabled,
                created_at=current.created_at,
            )
        )

    def restore_person(self, person: GalleryPerson) -> GalleryPerson:
        """Replace one person from persistence without changing session mappings."""

        current = self._people.get(person.person_id)
        if current is None:
            raise KeyError(f"unknown Gallery person: {person.person_id}")
        if person.label != current.label:
            raise ValueError(
                f"restored person label differs for person_id={person.person_id}"
            )
        restored = _copy_gallery_person(person)
        self._people[person.person_id] = restored
        return restored

    def all_people(self) -> tuple[GalleryPerson, ...]:
        """Return people in stable person_id order."""

        return tuple(self._people[person_id] for person_id in sorted(self._people))

    def remove(self, person_id: int) -> bool:
        """Remove a GalleryPerson and every mapping pointing to it."""

        if person_id not in self._people:
            return False
        del self._people[person_id]
        for target_id, mapped_person_id in list(
            self._session_target_to_person.items()
        ):
            if mapped_person_id == person_id:
                del self._session_target_to_person[target_id]
        return True

    def clear(self) -> None:
        """Clear Gallery people and associations without touching targets."""

        self._people.clear()
        self._session_target_to_person.clear()

    def person_for_session_target(self, target_id: int) -> GalleryPerson | None:
        """Return the Gallery person associated with one session target."""

        person_id = self._session_target_to_person.get(target_id)
        if person_id is None:
            return None
        person = self._people.get(person_id)
        if person is None:
            del self._session_target_to_person[target_id]
        return person

    def attach_session_target(self, target_id: int, person_id: int) -> bool:
        """Attach one current-session target to an existing Gallery person.

        The association is deliberately independent from Track IDs.  A target
        and a person may each have at most one active association.  Repeating
        the exact same association is idempotent; either side of a conflicting
        association raises ``ValueError`` instead of silently rebinding it.
        """

        if not isinstance(target_id, int) or isinstance(target_id, bool) or target_id < 1:
            raise ValueError("target_id must be a positive integer")
        if not isinstance(person_id, int) or isinstance(person_id, bool) or person_id < 1:
            raise ValueError("person_id must be a positive integer")
        if person_id not in self._people:
            raise KeyError(f"unknown Gallery person: {person_id}")

        mapped_person_id = self._session_target_to_person.get(target_id)
        if mapped_person_id is not None:
            if mapped_person_id == person_id:
                return True
            raise ValueError(
                f"session target {target_id} is already attached to "
                f"Gallery person {mapped_person_id}"
            )

        mapped_target_id = self.session_target_for_person_id(person_id)
        if mapped_target_id is not None:
            raise ValueError(
                f"Gallery person {person_id} is already attached to "
                f"session target {mapped_target_id}"
            )

        self._session_target_to_person[target_id] = person_id
        return True

    def session_target_for_person_id(self, person_id: int) -> int | None:
        """Return the current-session target attached to ``person_id``."""

        for target_id, mapped_person_id in self._session_target_to_person.items():
            if mapped_person_id == person_id:
                return target_id
        return None

    def attached_person_ids(self) -> frozenset[int]:
        """Return Gallery person IDs occupied by current session targets."""

        return frozenset(self._session_target_to_person.values())

    def detach_session_target(self, target_id: int) -> bool:
        """Remove one target mapping while retaining its GalleryPerson."""

        return self._session_target_to_person.pop(target_id, None) is not None

    def detach_all_session_targets(self, target_ids: Iterable[int] | None = None) -> None:
        """Remove target mappings only; GalleryPerson records remain."""

        if target_ids is None:
            self._session_target_to_person.clear()
            return
        for target_id in target_ids:
            self._session_target_to_person.pop(target_id, None)


def _copy_reference_bank(session_target: SessionTarget) -> list[np.ndarray]:
    if not session_target.reference_embeddings:
        raise ValueError(
            f"SessionTarget {session_target.target_id} has no reference embeddings"
        )

    references: list[np.ndarray] = []
    expected_shape: tuple[int, ...] | None = None
    for index, reference in enumerate(session_target.reference_embeddings):
        try:
            normalized = normalize_embedding(reference)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"SessionTarget {session_target.target_id} has invalid reference "
                f"embedding at index {index}"
            ) from exc
        if normalized.ndim != 1:
            raise ValueError(
                f"SessionTarget {session_target.target_id} reference embeddings "
                "must have shape (D,)"
            )
        if expected_shape is None:
            expected_shape = normalized.shape
        elif normalized.shape != expected_shape:
            raise ValueError(
                f"SessionTarget {session_target.target_id} reference dimensions "
                "do not match"
            )
        references.append(normalized.astype(np.float32, copy=True))
    return references


def _copy_gallery_person(person: GalleryPerson) -> GalleryPerson:
    """Deep-copy a GalleryPerson while preserving the normalized contract."""

    if not isinstance(person.label, str) or not person.label.strip():
        raise ValueError(f"GalleryPerson {person.person_id} has an invalid label")
    references = _copy_face_or_body_references(
        person.reference_embeddings,
        f"GalleryPerson {person.person_id} body",
    )
    face_references = _copy_face_or_body_references(
        person.face_reference_embeddings,
        f"GalleryPerson {person.person_id} face",
    )
    if not references and not face_references:
        raise ValueError(f"GalleryPerson {person.person_id} has no identity features")

    if references:
        try:
            centroid = normalize_embedding(person.centroid)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"GalleryPerson {person.person_id} has an invalid centroid"
            ) from exc
        if centroid.ndim != 1 or centroid.shape != references[0].shape:
            raise ValueError(
                f"GalleryPerson {person.person_id} centroid dimension does not match references"
            )
        centroid = centroid.astype(np.float32, copy=True)
    else:
        centroid = np.empty((0,), dtype=np.float32)

    if face_references:
        try:
            face_centroid = normalize_embedding(person.face_centroid)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"GalleryPerson {person.person_id} has an invalid face centroid"
            ) from exc
        if face_centroid.ndim != 1 or face_centroid.shape != face_references[0].shape:
            raise ValueError(
                f"GalleryPerson {person.person_id} face centroid dimension does not match references"
            )
        face_centroid = face_centroid.astype(np.float32, copy=True)
    else:
        face_centroid = np.empty((0,), dtype=np.float32)

    return GalleryPerson(
        person_id=person.person_id,
        label=person.label,
        reference_embeddings=references,
        centroid=centroid,
        face_reference_embeddings=face_references,
        face_centroid=face_centroid,
        recognition_enabled=bool(person.recognition_enabled),
        created_at=person.created_at,
    )


def _normalize_optional_embedding(
    embedding: np.ndarray | None,
    context: str,
) -> np.ndarray | None:
    if embedding is None:
        return None
    normalized = normalize_embedding(embedding)
    if normalized.ndim != 1:
        raise ValueError(f"{context} must have shape (D,)")
    return normalized.astype(np.float32, copy=True)


def _copy_face_or_body_references(
    references: Iterable[np.ndarray],
    context: str,
) -> list[np.ndarray]:
    copied: list[np.ndarray] = []
    expected_shape: tuple[int, ...] | None = None
    for index, reference in enumerate(references):
        try:
            normalized = normalize_embedding(reference)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{context} reference {index} is invalid") from exc
        if normalized.ndim != 1:
            raise ValueError(f"{context} references must have shape (D,)")
        if expected_shape is None:
            expected_shape = normalized.shape
        elif normalized.shape != expected_shape:
            raise ValueError(f"{context} reference dimensions do not match")
        copied.append(normalized.astype(np.float32, copy=True))
    return copied


def _copy_face_references(references: Iterable[np.ndarray]) -> list[np.ndarray]:
    return _copy_face_or_body_references(references, "face")


def _face_centroid(references: Iterable[np.ndarray]) -> np.ndarray:
    values = list(references)
    if not values:
        return np.empty((0,), dtype=np.float32)
    return normalize_embedding(np.mean(np.stack(values, axis=0), axis=0)).astype(
        np.float32, copy=True
    )


def _copy_centroid(
    session_target: SessionTarget,
    references: list[np.ndarray],
) -> np.ndarray:
    try:
        centroid = normalize_embedding(session_target.centroid)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"SessionTarget {session_target.target_id} has an invalid centroid"
        ) from exc
    if centroid.ndim != 1 or centroid.shape != references[0].shape:
        raise ValueError(
            f"SessionTarget {session_target.target_id} centroid dimension does not match references"
        )
    return centroid.astype(np.float32, copy=True)
