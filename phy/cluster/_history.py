"""History class for undo stack."""

from contextlib import contextmanager
from dataclasses import dataclass, replace

# ------------------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------------------


# ------------------------------------------------------------------------------
# History class
# ------------------------------------------------------------------------------


class History:
    """Implement a history of actions with an undo stack."""

    def __init__(self, base_item=None):
        self.clear(base_item)

    def clear(self, base_item=None):
        """Clear the history."""
        # List of changes, contains at least the base item.
        self._history = [base_item]
        # Index of the current item.
        self._index = 0

    @property
    def current_item(self):
        """Return the current element."""
        if self._history and self._index >= 0:
            self._check_index()
            return self._history[self._index]

    @property
    def current_position(self):
        """Current position in the history."""
        return self._index

    def _check_index(self):
        """Check that the index is without the bounds of _history."""
        assert 0 <= self._index <= len(self._history) - 1
        # There should always be the base item at least.
        assert len(self._history) >= 1

    def is_first(self):
        """Whether we are at the beginning of the stack."""
        return self._index == 1

    def is_last(self):
        """Whether we are at the end of the stack."""
        return self._index == len(self._history) - 1

    def iter(self, start=0, end=None):
        """Iterate through successive history items.

        Parameters
        ----------

        start : int
            Initial index for the loop.
        end : int
            Index of the last item to loop through + 1.

        """
        if end is None:
            end = self._index + 1
        elif end == 0:
            return
        if start >= end:
            return
        # Check arguments.
        assert 0 <= end <= len(self._history)
        assert 0 <= start <= end - 1
        for i in range(start, end):
            yield self._history[i]

    def __iter__(self):
        return self.iter()

    def __len__(self):
        return len(self._history)

    def add(self, item):
        """Add an item in the history."""
        self._check_index()
        # Possibly truncate the history up to the current point.
        self._history = self._history[: self._index + 1]
        # Append the item
        self._history.append(item)
        # Increment the index.
        self._index += 1
        self._check_index()
        # Check that the current element is what was provided to the function.
        assert id(self.current_item) == id(item)

    def back(self):
        """Go back in history if possible.

        Return the undone item.

        """
        if self._index <= 0:
            return None
        undone = self.current_item
        self._index -= 1
        self._check_index()
        return undone

    def undo(self):
        """Alias to back()."""
        return self.back()

    def forward(self):
        """Go forward in history if possible.

        Return the current item after going forward.

        """
        if self._index >= len(self._history) - 1:
            return None
        self._index += 1
        self._check_index()
        return self.current_item

    def redo(self):
        return self.forward()


@dataclass(frozen=True)
class CurationHistoryEntry:
    """Reversible data controllers plus the curation context around an action."""

    controllers: tuple = ()
    description: str = ''
    selection_before: object = None
    selection_after: object = None
    workflow_context: object = None
    workflow_context_after: object = None


def _undo_position(controller):
    """Return how many changes a controller of a `GlobalHistory` can undo."""
    if isinstance(controller, History):
        return controller.current_position
    stack = getattr(controller, '_undo_stack', None)
    return (controller._history if stack is None else stack).current_position


class GlobalHistory(History):
    """Merge several controllers with different undo stacks."""

    def __init__(self, process_ups=None, restore_context=None):
        super().__init__(CurationHistoryEntry())
        self.process_ups = process_ups
        self.restore_context = restore_context

    def action(
        self,
        *controllers,
        description='',
        selection_before=None,
        selection_after=None,
        workflow_context=None,
        workflow_context_after=None,
    ):
        """Register one or several controllers for this action."""
        self.add(
            CurationHistoryEntry(
                controllers=tuple(controllers),
                description=description,
                selection_before=selection_before,
                selection_after=selection_after,
                workflow_context=workflow_context,
                workflow_context_after=workflow_context_after,
            )
        )

    def add_to_current_action(self, controller):
        """Add a controller to the current action."""
        item = self.current_item
        self._history[self._index] = replace(
            item,
            controllers=item.controllers + (controller,),
        )

    @contextmanager
    def register_on_error(self, *controllers, to_current_action=False, **context):
        """Keep this history in step with the controllers when the code inside raises.

        A controller records a change, then emits an event. When a handler of this event raises,
        the change is made but the caller never registers it with `action()`: the next undo
        would undo it in place of an earlier action. Here, every change that the controllers
        recorded before the exception is registered as one action, with the given `context`, or
        added to the current action. Nothing is done when the code inside succeeds.

        """
        unique = list({id(controller): controller for controller in controllers}.values())
        before = [_undo_position(controller) for controller in unique]
        start = self.current_position
        try:
            yield
        except Exception:
            # An action started meanwhile, by a handler, has registered its own changes.
            meanwhile = [
                id(controller)
                for entry in self._history[start + 1 : self._index + 1]
                for controller in entry.controllers
            ]
            changed = []
            for controller, position in zip(unique, before):
                n_changes = _undo_position(controller) - position - meanwhile.count(id(controller))
                changed.extend([controller] * n_changes)
            if to_current_action:
                for controller in changed:
                    self.add_to_current_action(controller)
            elif changed:
                self.action(*changed, **context)
            raise

    def update_current_context(self, **kwargs):
        """Update contextual fields on the current action before undoing it."""
        self._history[self._index] = replace(self.current_item, **kwargs)

    def _restore(self, entry, selection, direction):
        if self.restore_context is not None and selection is not None:
            context = (
                entry.workflow_context_after
                if direction == 'redo' and entry.workflow_context_after is not None
                else entry.workflow_context
            )
            self.restore_context(selection, context, direction)

    def _apply(self, entry, selection, direction):
        """Undo or redo an action in all its controllers, then restore the context.

        When a handler of the event of one controller raises, the others still follow, so that
        their stacks stay in step with this one. The first exception is raised at the end.

        """
        ups, error = [], None
        for controller in entry.controllers:
            try:
                ups.append(getattr(controller, direction)())
            except Exception as e:
                error = error or e
        try:
            self._restore(entry, selection, direction)
        finally:
            if error is not None:
                raise error
        return tuple(ups)

    def undo(self):
        """Undo the last action.

        This will call `undo()` on all controllers involved in this action.

        """
        entry = self.back()
        if entry is None:
            ups = ()
        else:
            ups = self._apply(entry, entry.selection_before, 'undo')
        if self.process_ups is not None:
            return self.process_ups(ups)
        else:
            return ups

    def redo(self):
        """Redo the last action.

        This will call `redo()` on all controllers involved in this action.

        """
        entry = self.forward()
        if entry is None:
            ups = ()
        else:
            ups = self._apply(entry, entry.selection_after, 'redo')
        if self.process_ups is not None:
            return self.process_ups(ups)
        else:
            return ups
