import { Suspense } from "react";
import { Spinner } from "@/components/ui";
import { TicketView } from "@/components/TicketView";

// The ticket id comes from the URL (a runtime value), so the client view streams in
// inside Suspense while the rest of the page is prerendered (Cache Components).
export default function TicketPage() {
  return (
    <Suspense fallback={<Spinner label="Loading ticket" />}>
      <TicketView />
    </Suspense>
  );
}
