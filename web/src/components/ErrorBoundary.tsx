import { Component, type ReactNode } from "react";

// Catches render errors so a broken canvas or bad payload never blanks the
// whole app. Shows a recoverable panel with a reload + dismiss action.
interface State { error: Error | null }

export default class ErrorBoundary extends Component<{ children: ReactNode }, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: { componentStack: string }) {
    // surfaced in the console for the browser QA zero-console-error check
    console.error("DELPHINUS UI error:", error, info.componentStack);
  }

  render() {
    if (this.state.error) {
      return (
        <div className="mx-auto max-w-[640px] px-8 py-16" role="alert">
          <div className="label-caps">Something went wrong</div>
          <p className="mt-2 text-[15px] font-medium">
            The interface hit an unexpected error.
          </p>
          <p className="mt-2 text-[13px] leading-relaxed text-secondary">
            Your recording and any scans are safe on the server — reload the page to recover.
            {this.state.error.message ? ` (${this.state.error.message})` : ""}
          </p>
          <div className="mt-5 flex gap-2">
            <button className="primary-btn" onClick={() => window.location.reload()}>Reload page</button>
            <button className="ghost-btn" onClick={() => this.setState({ error: null })}>Try again</button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
